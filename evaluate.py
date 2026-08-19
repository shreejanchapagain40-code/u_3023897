
from __future__ import annotations
import argparse, json, logging, os, sys, time

import numpy as np

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)-7s | %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("evaluate")


def load_config() -> dict:
    import yaml
    with open("config.yaml") as f:
        return yaml.safe_load(f)


def parse_args():
    p = argparse.ArgumentParser(description="Deep evaluation of a trained mask-compliance model")
    p.add_argument("--model", required=True,
                   choices=["custom_cnn", "mobilenetv2", "resnet50", "yolov8n_cls"])
    p.add_argument("--weights", required=True, help="Path to trained weights")
    return p.parse_args()


def model_size_mb(weights: str) -> float:
    try:
        return round(os.path.getsize(weights) / (1024 * 1024), 2)
    except OSError:
        return float("nan")


def measure_latency(forward_fn, n_warmup: int = 5, n_runs: int = 50) -> float:
    for _ in range(n_warmup):
        forward_fn()
    t0 = time.perf_counter()
    for _ in range(n_runs):
        forward_fn()
    elapsed = time.perf_counter() - t0
    return (elapsed / n_runs) * 1000.0


def crowd_degradation(per_crop_ms: float, crowd_sizes: list[int]) -> dict:
    results = {}
    for n in crowd_sizes:
        total_ms = per_crop_ms * n
        fps = 1000.0 / total_ms if total_ms > 0 else float("nan")
        results[str(n)] = round(fps, 2)
    log.info("Crowd degradation (per-crop=%.2fms): %s", per_crop_ms, results)
    return results


def save_confusion_matrix(cm, classes, name, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns

        plt.figure(figsize=(5, 4.2))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=classes, yticklabels=classes)
        plt.xlabel("Predicted"); plt.ylabel("Actual")
        plt.title(f"Confusion Matrix - {name}")
        plt.tight_layout()
        path = os.path.join(out_dir, f"{name}_confusion_matrix.png")
        plt.savefig(path, dpi=150)
        plt.close()
        log.info("Saved confusion matrix -> %s", path)
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not save confusion matrix: %s", exc)


def save_crowd_curve(crowd: dict, name: str, out_dir: str):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        xs = [int(k) for k in crowd.keys()]
        ys = list(crowd.values())
        plt.figure(figsize=(6, 4.5))
        plt.plot(xs, ys, marker="o")
        plt.xlabel("Simultaneous subjects in frame")
        plt.ylabel("Sustained FPS")
        plt.title(f"Crowd Degradation Curve - {name}")
        plt.grid(alpha=0.3); plt.tight_layout()
        path = os.path.join(out_dir, f"{name}_crowd_degradation.png")
        plt.savefig(path, dpi=150)
        plt.close()
        log.info("Saved crowd degradation curve -> %s", path)
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not save crowd curve: %s", exc)


def finalize_and_save(name: str, classes: list[str], all_labels: list[int], all_preds: list[int],
                       latency_ms: float, weights_path: str, cfg: dict, out_dir: str):
    from sklearn.metrics import (precision_recall_fscore_support, accuracy_score,
                                  matthews_corrcoef, confusion_matrix)
    import pandas as pd

    precision, recall, f1, support = precision_recall_fscore_support(
        all_labels, all_preds, labels=range(len(classes)), zero_division=0)
    acc = accuracy_score(all_labels, all_preds)
    mcc = matthews_corrcoef(all_labels, all_preds)

    per_class = [{"Class": classes[i], "Precision": round(float(precision[i]), 4),
                  "Recall": round(float(recall[i]), 4), "F1": round(float(f1[i]), 4),
                  "Support": int(support[i])} for i in range(len(classes))]
    pd.DataFrame(per_class).to_csv(os.path.join(out_dir, f"{name}_per_class_metrics.csv"), index=False)
    log.info("Per-class:\n%s", pd.DataFrame(per_class).to_string(index=False))

    fps = 1000.0 / latency_ms if latency_ms > 0 else float("nan")
    overall = {
        "Accuracy": round(float(acc), 4),
        "Macro_F1": round(float(np.mean(f1)), 4),
        "MCC": round(float(mcc), 4),
        "Inference_ms": round(latency_ms, 2),
        "FPS": round(fps, 1),
        "Model_size_MB": model_size_mb(weights_path),
    }
    log.info("OVERALL [%s]: %s", name, overall)

    cm = confusion_matrix(all_labels, all_preds, labels=range(len(classes)))
    save_confusion_matrix(cm, classes, name, out_dir)

    crowd = crowd_degradation(latency_ms, cfg["crowd_sizes"])
    save_crowd_curve(crowd, name, out_dir)

    summary = {"model": name, "overall": overall, "per_class": per_class, "crowd_fps": crowd,
               "weights": weights_path}
    with open(os.path.join(out_dir, f"{name}_evaluation_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    log.info("Saved %s_evaluation_summary.json", name)


# =============================================================================
# PATH A: torch classifiers (custom_cnn / mobilenetv2 / resnet50)
# =============================================================================
def evaluate_torch_classifier(name: str, weights_path: str, cfg: dict, out_dir: str):
    import torch
    from torch.utils.data import DataLoader
    from augmentations import build_eval_transform
    from dataset import MaskComplianceDataset
    from models import build_model

    classes = cfg["classes"]
    img_size = cfg["classifier_img_size"]
    device = torch.device("cpu")  # dissertation's CPU-only evaluation strategy

    model = build_model(name, num_classes=len(classes))
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device).eval()

    test_ds = MaskComplianceDataset(os.path.join(cfg["data_dir"], "test"), classes,
                                    transform=build_eval_transform(img_size))
    test_loader = DataLoader(test_ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=2)

    all_preds, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in test_loader:
            outputs = model(imgs)
            preds = outputs.argmax(dim=1).numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.numpy().tolist())

    dummy = torch.randn(1, 3, img_size, img_size)
    with torch.no_grad():
        latency_ms = measure_latency(lambda: model(dummy), n_warmup=5, n_runs=50)

    finalize_and_save(name, classes, all_labels, all_preds, latency_ms, weights_path, cfg, out_dir)


# =============================================================================
# PATH B: yolov8n-cls (Ultralytics classification model)
# =============================================================================
def evaluate_yolo_cls(weights_path: str, cfg: dict, out_dir: str):
    from ultralytics import YOLO
    import numpy as np

    classes = cfg["classes"]
    img_size = cfg["classifier_img_size"]
    model = YOLO(weights_path)
    model_names = model.names  # index -> class-name mapping learned during training

    test_dir = os.path.join(cfg["data_dir"], "test")
    exts = (".jpg", ".jpeg", ".png", ".bmp")

    all_preds, all_labels = [], []
    for cls_idx, cls in enumerate(classes):
        cls_dir = os.path.join(test_dir, cls)
        if not os.path.isdir(cls_dir):
            continue
        files = [os.path.join(cls_dir, f) for f in os.listdir(cls_dir) if f.lower().endswith(exts)]
        for fpath in files:
            r = model.predict(fpath, verbose=False)[0]
            pred_name = model_names[int(r.probs.top1)]
            # map the model's own class-name back to our class index
            pred_idx = classes.index(pred_name) if pred_name in classes else cls_idx
            all_preds.append(pred_idx)
            all_labels.append(cls_idx)

    dummy = np.random.randint(0, 255, (img_size, img_size, 3), dtype=np.uint8)
    latency_ms = measure_latency(lambda: model.predict(dummy, verbose=False), n_warmup=5, n_runs=30)

    finalize_and_save("yolov8n_cls", classes, all_labels, all_preds, latency_ms,
                       weights_path, cfg, out_dir)


# =============================================================================
# ORCHESTRATION
# =============================================================================
def main() -> int:
    args = parse_args()
    cfg = load_config()

    if not os.path.isfile(args.weights):
        log.error("Weights not found: %s", args.weights)
        return 1

    out_dir = cfg["results_dir"]
    os.makedirs(out_dir, exist_ok=True)

    try:
        if args.model == "yolov8n_cls":
            evaluate_yolo_cls(args.weights, cfg, out_dir)
        else:
            evaluate_torch_classifier(args.model, args.weights, cfg, out_dir)
        log.info("EVALUATION COMPLETE - outputs in %s", out_dir)
        return 0
    except Exception as exc:  # noqa: BLE001
        log.exception("Evaluation failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
