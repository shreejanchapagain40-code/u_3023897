
from __future__ import annotations
import logging, os, sys, time

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)-7s | %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("train_yolo_cls")


def load_config() -> dict:
    import yaml
    with open("config.yaml") as f:
        return yaml.safe_load(f)


def preflight(cfg: dict):
    try:
        import torch
        from ultralytics import YOLO  # noqa: F401
    except ImportError as exc:
        raise SystemExit(f"Missing dependency: {exc}. Install with: pip install ultralytics")

    if not os.path.isdir(cfg["data_dir"]):
        raise SystemExit(
            f"Dataset dir not found: '{cfg['data_dir']}'.\n"
            "  -> Run reorganize_dataset.py first, then data_prep.py to validate."
        )

    gpu = torch.cuda.is_available()
    log.info("GPU available: %s", gpu)
    if not gpu:
        log.warning("No GPU detected - training will be SLOW. Use Colab (Runtime -> GPU).")
    os.makedirs(cfg["results_dir"], exist_ok=True)
    os.makedirs(cfg["weights_dir"], exist_ok=True)


def train_yolo_cls(cfg: dict) -> dict | None:
    from ultralytics import YOLO
    log.info("=" * 60)
    log.info("TRAINING yolov8n-cls")
    log.info("=" * 60)

    try:
        model = YOLO("yolov8n-cls.pt")  # ImageNet-pretrained classification backbone

        t0 = time.time()
        model.train(
            data=os.path.abspath(cfg["data_dir"]),   # ImageFolder root: train/ val/ (test/ optional)
            epochs=cfg["epochs"],
            imgsz=cfg["classifier_img_size"],
            batch=cfg["batch_size"],
            patience=cfg["early_stop_patience"],
            seed=cfg["seed"],
            name="mask_compliance_yolov8n_cls",
            project=cfg["runs_dir"],
            verbose=True,
        )
        train_time = time.time() - t0

        metrics = model.val(split="test")
        infer_ms = float(metrics.speed.get("inference", 0.0))
        fps = round(1000.0 / infer_ms, 1) if infer_ms > 0 else float("nan")
        top1 = float(metrics.top1) if hasattr(metrics, "top1") else float("nan")

        row = {
            "Model": "yolov8n-cls",
            "Top1_Acc": round(top1, 4),
            "Inference(ms)": round(infer_ms, 2),
            "FPS": fps,
            "Train(min)": round(train_time / 60, 1),
        }
        log.info("yolov8n-cls -> top1_acc=%.4f  FPS=%.1f", top1, fps)

        best_pt = os.path.join(cfg["runs_dir"], "mask_compliance_yolov8n_cls", "weights", "best.pt")
        if os.path.isfile(best_pt):
            import shutil
            dest = os.path.join(cfg["weights_dir"], "yolov8n_cls_best.pt")
            shutil.copy2(best_pt, dest)
            log.info("Copied best weights -> %s", dest)

        return row
    except Exception as exc:  # noqa: BLE001
        log.exception("yolov8n-cls training/eval failed: %s", exc)
        return None


def main() -> int:
    cfg = load_config()
    log.info("YOLOv8-NANO CLASSIFIER TRAINING PIPELINE STARTING")
    try:
        preflight(cfg)
        row = train_yolo_cls(cfg)
        if row is None:
            return 1
        import pandas as pd
        df = pd.DataFrame([row])
        path = os.path.join(cfg["results_dir"], "yolov8n_cls_result.csv")
        df.to_csv(path, index=False)
        log.info("Saved result -> %s", path)
        log.info("PIPELINE COMPLETE")
        return 0
    except SystemExit as exc:
        log.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
