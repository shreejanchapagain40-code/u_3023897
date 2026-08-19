
from __future__ import annotations
import argparse, logging, sys
from collections import Counter

try:
    import cv2
except ImportError:
    cv2 = None

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)-7s | %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("realtime")

# BGR. Amber for incorrect wear - a distinct state, but still a failure.
CLASS_COLORS = {
    "with_mask": (0, 200, 0),         # green - compliant
    "incorrect_mask": (0, 165, 255),  # amber - worn, but nose exposed
    "without_mask": (0, 0, 255),      # red   - no mask
}

NON_COMPLIANT = {"incorrect_mask", "without_mask"}


def parse_args():
    p = argparse.ArgumentParser(description="Real-time PPE mask-compliance monitor")
    p.add_argument("--model", required=True,
                   choices=["custom_cnn", "mobilenetv2", "resnet50", "yolov8n_cls"])
    p.add_argument("--weights", required=True, help="Path to trained weights")
    p.add_argument("--source", default="0", help="'0' for webcam, or a path to a video file")
    p.add_argument("--save", default=None, help="Optional output video path (e.g. out.mp4)")
    return p.parse_args()


def load_config() -> dict:
    import yaml
    with open("config.yaml") as f:
        return yaml.safe_load(f)


def build_classifier_fn(args, cfg):
    classes = cfg["classes"]
    img_size = cfg["classifier_img_size"]

    if args.model == "yolov8n_cls":
        from ultralytics import YOLO
        model = YOLO(args.weights)
        model_names = model.names

        def predict(rgb_crop):
            r = model.predict(rgb_crop, verbose=False)[0]
            name = model_names[int(r.probs.top1)]
            return name if name in classes else classes[0]
        return predict

    import torch
    from models import build_model
    from augmentations import build_eval_transform

    device = torch.device("cpu")
    model = build_model(args.model, num_classes=len(classes))
    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.to(device).eval()
    eval_tf = build_eval_transform(img_size)

    def predict(rgb_crop):
        tensor_img = eval_tf(image=rgb_crop)["image"]
        tensor_img = torch.from_numpy(tensor_img.transpose(2, 0, 1)).float().unsqueeze(0)
        with torch.no_grad():
            pred_idx = int(model(tensor_img).argmax(dim=1).item())
        return classes[pred_idx]
    return predict


def draw_summary(annotated, counts: Counter):
    total = sum(counts.values())
    y = 30
    cv2.putText(annotated, f"Subjects in frame: {total}", (10, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    for cls_name, color in CLASS_COLORS.items():
        n = counts.get(cls_name, 0)
        y += 28
        cv2.putText(annotated, f"{cls_name}: {n}", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    n_bad = sum(counts.get(c, 0) for c in NON_COMPLIANT)
    if n_bad:
        y += 34
        cv2.putText(annotated, f"NON-COMPLIANCE DETECTED ({n_bad})", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)


def main() -> int:
    args = parse_args()
    cfg = load_config()

    if cv2 is None:
        log.error("Missing dependency: opencv-python. Install: pip install opencv-python")
        return 1

    predict = build_classifier_fn(args, cfg)

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_detector = cv2.CascadeClassifier(cascade_path)
    if face_detector.empty():
        log.error("Could not load Haar cascade from '%s'.", cascade_path)
        return 1

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        log.error("Could not open source '%s'. Check the webcam index or file path.", args.source)
        return 1

    writer = None
    if args.save:
        try:
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(args.save, fourcc, fps, (w, h))
        except Exception as exc:  # noqa: BLE001
            log.warning("Could not create output video: %s", exc)

    log.info("Running (%s). Press 'q' to quit.", args.model)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                log.info("End of stream.")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                                    minSize=(60, 60))

            counts = Counter()
            annotated = frame.copy()
            for (x, y, w, h) in faces:
                crop = frame[y:y + h, x:x + w]
                if crop.size == 0:
                    continue
                rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                cls_name = predict(rgb_crop)
                counts[cls_name] += 1
                color = CLASS_COLORS.get(cls_name, (255, 255, 255))
                cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
                cv2.putText(annotated, cls_name, (x, max(0, y - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            draw_summary(annotated, counts)
            if writer is not None:
                writer.write(annotated)
            cv2.imshow("PPE Mask Compliance Monitor (press q to quit)", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        log.info("Interrupted by user.")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    log.info("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
