
from __future__ import annotations
from collections import Counter

import cv2
import gradio as gr
import torch
import yaml

with open("config.yaml") as f:
    CFG = yaml.safe_load(f)

CLASSES = CFG["classes"]
IMG_SIZE = CFG["classifier_img_size"]
CLASS_COLORS = {
    "with_mask": (0, 200, 0),         # green - compliant
    "incorrect_mask": (0, 165, 255),  # amber - worn, but nose exposed
    "without_mask": (0, 0, 255),      # red   - no mask
}

NON_COMPLIANT = {"incorrect_mask", "without_mask"}

_torch_cache = {}
_yolo_cache = {}


def get_torch_model(model_name: str, weights_path: str):
    from models import build_model
    key = (model_name, weights_path)
    if key not in _torch_cache:
        model = build_model(model_name, num_classes=len(CLASSES))
        model.load_state_dict(torch.load(weights_path, map_location="cpu"))
        model.eval()
        _torch_cache[key] = model
    return _torch_cache[key]


def get_yolo_cls(weights_path: str):
    from ultralytics import YOLO
    if weights_path not in _yolo_cache:
        _yolo_cache[weights_path] = YOLO(weights_path)
    return _yolo_cache[weights_path]


def detect(image, model_name, weights_path):
    if image is None:
        return None, "Please upload an image."
    if not weights_path:
        return None, "Please provide a path to trained weights."

    try:
        frame_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        face_detector = cv2.CascadeClassifier(cascade_path)
        faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                                minSize=(60, 60))

        if model_name == "yolov8n_cls":
            model = get_yolo_cls(weights_path)
        else:
            from augmentations import build_eval_transform
            eval_tf = build_eval_transform(IMG_SIZE)
            model = get_torch_model(model_name, weights_path)

        counts = Counter()
        annotated = frame_bgr.copy()
        for (x, y, w, h) in faces:
            crop = frame_bgr[y:y + h, x:x + w]
            if crop.size == 0:
                continue
            rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

            if model_name == "yolov8n_cls":
                r = model.predict(rgb_crop, verbose=False)[0]
                cls_name = model.names[int(r.probs.top1)]
                if cls_name not in CLASSES:
                    cls_name = CLASSES[0]
            else:
                tensor_img = eval_tf(image=rgb_crop)["image"]
                tensor_img = torch.from_numpy(tensor_img.transpose(2, 0, 1)).float().unsqueeze(0)
                with torch.no_grad():
                    pred_idx = int(model(tensor_img).argmax(dim=1).item())
                cls_name = CLASSES[pred_idx]

            counts[cls_name] += 1
            color = CLASS_COLORS.get(cls_name, (255, 255, 255))
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
            cv2.putText(annotated, cls_name, (x, max(0, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    except Exception as exc:  # noqa: BLE001
        return None, f"Error running inference: {exc}"

    total = sum(counts.values())
    lines = [f"**Subjects detected:** {total}", ""]
    for cls_name in CLASSES:
        lines.append(f"- {cls_name}: **{counts.get(cls_name, 0)}**")
    n_bad = sum(counts.get(c, 0) for c in NON_COMPLIANT)
    if n_bad:
        lines.append("")
        lines.append(f"### ⚠️ Non-compliance detected ({n_bad} of {total})")
        if counts.get("incorrect_mask", 0):
            lines.append(f"- {counts['incorrect_mask']} wearing a mask incorrectly "
                         "(nose exposed — offers little respiratory protection)")
    return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), "\n".join(lines)


with gr.Blocks(title="PPE Mask Compliance Monitor") as demo:
    gr.Markdown(
        "# PPE Mask Compliance Monitor\n"
        "Upload an image to detect respiratory PPE compliance per face: "
        "**with_mask**, **incorrect_mask** (worn, nose exposed) or **without_mask**."
    )
    with gr.Row():
        with gr.Column():
            input_image = gr.Image(type="numpy", label="Upload image")
            model_name = gr.Dropdown(["custom_cnn", "mobilenetv2", "resnet50", "yolov8n_cls"],
                                     value="resnet50", label="Model")
            weights_path = gr.Textbox(value="weights/resnet50_best.pt",
                                      label="Path to trained weights")
            run_btn = gr.Button("Scan", variant="primary")
        with gr.Column():
            output_image = gr.Image(label="Detections")
            output_text = gr.Markdown(label="Summary")

    run_btn.click(fn=detect, inputs=[input_image, model_name, weights_path],
                  outputs=[output_image, output_text])

    gr.Markdown(
        "Classes: with_mask · incorrect_mask · without_mask · "
        "No raw images or identities are stored — "
        "anonymized compliance flags only. MSc Computer Science Final Project"
    )


if __name__ == "__main__":
    demo.launch(share=True)
