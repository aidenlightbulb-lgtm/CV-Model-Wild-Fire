import os
import time
import torch
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

from model import build_model
from dataset import WildfireMultiModalDataset, get_transforms
from train import scan_flame3, scan_wildfire


def evaluate_split(model, data_list, device, batch_size=32):
    """Runs inference on a dataset split and computes GCRSEF metrics."""
    ds = WildfireMultiModalDataset(
        data_list,
        transform=get_transforms(is_train=False),
        rgb_transform=None,
        is_train=False,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=(device.type == "cuda"))

    all_probs, all_targets = [], []
    model.eval()
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            probs = torch.sigmoid(logits).cpu().numpy().flatten()
            all_probs.extend(probs)
            all_targets.extend(labels.numpy().flatten())

    all_probs = np.array(all_probs)
    all_targets = np.array(all_targets, dtype=int)
    all_preds = (all_probs > 0.5).astype(int)

    acc = accuracy_score(all_targets, all_preds)
    prec = precision_score(all_targets, all_preds, zero_division=0)
    rec = recall_score(all_targets, all_preds, zero_division=0)
    f1 = f1_score(all_targets, all_preds, zero_division=0)
    try:
        auc = roc_auc_score(all_targets, all_probs)
    except ValueError:
        auc = float("nan")

    tn, fp, fn, tp = confusion_matrix(all_targets, all_preds, labels=[0, 1]).ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr = fp / (tn + fp) if (tn + fp) > 0 else 0.0

    return {
        "n": len(all_targets),
        "acc": acc,
        "prec": prec,
        "rec": rec,
        "spec": spec,
        "fpr": fpr,
        "f1": f1,
        "auc": auc,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def benchmark_edge_latency(model, device, num_warmup=10, num_runs=50):
    """Measures single-frame inference latency (ms) and throughput (FPS)."""
    model.eval()
    dummy_input = torch.randn(1, 4, 512, 640, device=device)

    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(dummy_input)
        if device.type == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()
        for _ in range(num_runs):
            _ = model(dummy_input)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

    avg_ms = (elapsed / num_runs) * 1000.0
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
    return avg_ms, fps


def print_metrics_table(title, m):
    print(f"\n--- {title} (N = {m['n']}) ---")
    print(f"  Accuracy              : {m['acc'] * 100:.2f}%")
    print(f"  Precision             : {m['prec'] * 100:.2f}%")
    print(f"  Recall (Sensitivity)  : {m['rec'] * 100:.2f}%")
    print(f"  Specificity (TNR)     : {m['spec'] * 100:.2f}%")
    print(f"  False Positive Rate   : {m['fpr'] * 100:.2f}%")
    print(f"  F1-Score              : {m['f1']:.4f}")
    print(f"  ROC-AUC               : {m['auc']:.4f}")
    print(f"  Confusion Matrix      : TN={m['tn']}, FP={m['fp']}, FN={m['fn']}, TP={m['tp']}")


def main():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(current_dir, ".."))
    weights_path = os.path.join(project_root, "weights", "best_model.pt")

    if not os.path.exists(weights_path):
        print(f"[ERROR] Model checkpoint not found at: {weights_path}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 68)
    print("  GCRSEF WILDFIRE MULTI-MODAL CV EVALUATION & ABLATION SUITE")
    print("=" * 68)
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Device            : {device} ({dev_name})")
    print(f"Checkpoint        : {weights_path}")

    model = build_model(pretrained=False).to(device)
    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    num_params = sum(p.numel() for p in model.parameters())
    fp32_size_mb = (num_params * 4) / (1024 ** 2)
    avg_ms, fps = benchmark_edge_latency(model, device)
    print(f"Architecture      : {model.__class__.__name__}")
    print(f"Parameters        : {num_params:,} ({fp32_size_mb:.2f} MB pure FP32 weights)")
    print(f"Single-Frame Speed: {avg_ms:.2f} ms/frame ({fps:.1f} FPS on {device.type.upper()})")

    wildfire_test_dir = os.path.join(project_root, "the_wildfire_dataset_2n_version", "test")
    wildfire_test = scan_wildfire(wildfire_test_dir)
    if wildfire_test:
        test_metrics = evaluate_split(model, wildfire_test, device)
        print_metrics_table("1. Held-Out Test Set (The Wildfire Dataset - RGB Only)", test_metrics)

    flame3_root = os.path.join(project_root, "FLAME 3 CV Dataset (Sycan Marsh)")
    flame3_fire = scan_flame3(os.path.join(flame3_root, "Fire"), label=1)
    flame3_nofire = scan_flame3(os.path.join(flame3_root, "No Fire"), label=0)

    if flame3_fire and flame3_nofire:
        fire_val = flame3_fire[int(0.8 * len(flame3_fire)):]
        nofire_val = flame3_nofire[int(0.8 * len(flame3_nofire)):]

        flame3_val_4c = fire_val + nofire_val
        flame3_val_rgb_only = [
            {"rgb_path": item["rgb_path"], "thermal_path": None, "label": item["label"]}
            for item in flame3_val_4c
        ]

        m_4c = evaluate_split(model, flame3_val_4c, device)
        m_rgb = evaluate_split(model, flame3_val_rgb_only, device)

        print_metrics_table("2A. FLAME 3 Held-Out Sequence (4-Channel: RGB + Thermal TIFF)", m_4c)
        print_metrics_table("2B. FLAME 3 Modality Ablation (3-Channel: RGB Only, Thermal Zeroed)", m_rgb)

    print("\n" + "=" * 68)


if __name__ == "__main__":
    main()

