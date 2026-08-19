
from __future__ import annotations
import argparse, logging, os, sys, time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from augmentations import build_train_transform, build_eval_transform
from dataset import MaskComplianceDataset
from models import build_model, count_params, MODEL_REGISTRY

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)-7s | %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("train_classifiers")


def load_config() -> dict:
    import yaml
    with open("config.yaml") as f:
        return yaml.safe_load(f)


def parse_args():
    p = argparse.ArgumentParser(description="Train mask-compliance classifiers")
    p.add_argument("--model", choices=list(MODEL_REGISTRY.keys()) + ["all"], default="all")
    return p.parse_args()


def get_dataloaders(cfg: dict):
    img_size = cfg["classifier_img_size"]
    classes = cfg["classes"]
    data_dir = cfg["data_dir"]

    train_tf = build_train_transform(img_size, cfg)
    eval_tf = build_eval_transform(img_size)

    train_ds = MaskComplianceDataset(os.path.join(data_dir, "train"), classes,
                                     transform=train_tf,
                                     synthetic_overlay_prob=cfg["augmentation"].get(
                                         "synthetic_mask_overlay_prob", 0.0))
    val_ds = MaskComplianceDataset(os.path.join(data_dir, "val"), classes, transform=eval_tf)
    test_ds = MaskComplianceDataset(os.path.join(data_dir, "test"), classes, transform=eval_tf)

    bs = cfg["batch_size"]
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=2)
    return train_loader, val_loader, test_loader


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train() if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0
    torch.set_grad_enabled(train)
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        if train:
            optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        if train:
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * imgs.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += imgs.size(0)
    torch.set_grad_enabled(True)
    return total_loss / total, correct / total


def train_one_model(name: str, cfg: dict, loaders, device) -> dict:
    train_loader, val_loader, test_loader = loaders
    log.info("=" * 60)
    log.info("TRAINING %s", name)
    log.info("=" * 60)

    model = build_model(name, num_classes=len(cfg["classes"])).to(device)
    n_params = count_params(model)
    log.info("%s -> %d trainable parameters", name, n_params)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    # simple per-epoch LR decay, matching "decay 1e-4/epoch" in the dissertation
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda epoch: 1.0 / (1.0 + cfg["lr_decay_per_epoch"] * epoch))

    best_val_acc = 0.0
    best_state = None
    patience = cfg["early_stop_patience"]
    epochs_without_improve = 0
    history = []

    os.makedirs(cfg["weights_dir"], exist_ok=True)
    t0 = time.time()

    for epoch in range(1, cfg["epochs"] + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
        scheduler.step()

        log.info("[%s] epoch %2d/%d  train_loss=%.4f train_acc=%.4f  val_loss=%.4f val_acc=%.4f",
                  name, epoch, cfg["epochs"], train_loss, train_acc, val_loss, val_acc)
        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                        "val_loss": val_loss, "val_acc": val_acc})

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_without_improve = 0
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= patience:
                log.info("[%s] Early stopping at epoch %d (patience=%d).", name, epoch, patience)
                break

    train_time = time.time() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    weights_path = os.path.join(cfg["weights_dir"], f"{name}_best.pt")
    torch.save(model.state_dict(), weights_path)
    log.info("[%s] Saved best weights -> %s", name, weights_path)

    # Held-out test accuracy for the comparison table
    test_loss, test_acc = run_epoch(model, test_loader, criterion, optimizer, device, train=False)

    return {
        "Model": name,
        "Params": n_params,
        "Best_Val_Acc": round(best_val_acc, 4),
        "Test_Acc": round(test_acc, 4),
        "Train_Time_min": round(train_time / 60, 1),
        "history": history,
        "weights_path": weights_path,
    }


def save_training_curves(results: list[dict], out_dir: str):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.figure(figsize=(8, 5))
        for r in results:
            epochs = [h["epoch"] for h in r["history"]]
            val_acc = [h["val_acc"] for h in r["history"]]
            plt.plot(epochs, val_acc, marker="o", label=r["Model"])
        plt.xlabel("Epoch"); plt.ylabel("Validation accuracy")
        plt.title("Validation Accuracy per Epoch (Mask Compliance Classifiers)")
        plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
        path = os.path.join(out_dir, "training_curves.png")
        plt.savefig(path, dpi=150)
        plt.close()
        log.info("Saved training curves -> %s", path)
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not save training curves: %s", exc)


def main() -> int:
    args = parse_args()
    cfg = load_config()
    os.makedirs(cfg["results_dir"], exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Device: %s", device)
    if device.type == "cpu":
        log.warning("No GPU detected - classifier training will be slow. "
                    "Consider Google Colab (Runtime -> GPU).")

    loaders = get_dataloaders(cfg)
    names = list(MODEL_REGISTRY.keys()) if args.model == "all" else [args.model]

    results = []
    for name in names:
        results.append(train_one_model(name, cfg, loaders, device))

    import pandas as pd
    df = pd.DataFrame([{k: v for k, v in r.items() if k != "history"} for r in results])
    df = df.sort_values("Test_Acc", ascending=False)
    log.info("\n===== CLASSIFIER COMPARISON =====\n%s", df.to_string(index=False))
    csv_path = os.path.join(cfg["results_dir"], "classifier_comparison.csv")
    df.to_csv(csv_path, index=False)
    log.info("Saved comparison -> %s", csv_path)

    save_training_curves(results, cfg["results_dir"])
    log.info("CLASSIFIER TRAINING COMPLETE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
