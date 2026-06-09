import contextlib
import csv
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[1]
HW1 = ROOT / "大作业1代码"
MODEL_HW1 = ROOT / "模型与数据集" / "大作业1"
OUT = ROOT / "实验结果"


def add_hw1_path():
    path = str(HW1)
    if path in sys.path:
        sys.path.remove(path)
    sys.path.insert(0, path)


def minimized_angle_np(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def make_dataset_zip(split, size, seed):
    MODEL_HW1.mkdir(parents=True, exist_ok=True)
    data_dir = MODEL_HW1 / f"hw1_{split}_dataset_{size}"
    zip_path = MODEL_HW1 / f"hw1_{split}_dataset_{size}.zip"
    if zip_path.exists():
        with zipfile.ZipFile(zip_path) as z:
            image_count = sum(n.endswith(".png") for n in z.namelist())
            label_count = sum(n.endswith(".npy") for n in z.namelist())
        if image_count == size and label_count == size:
            return zip_path
        zip_path.unlink()

    add_hw1_path()
    from make_data import make_dataset

    cwd = os.getcwd()
    os.chdir(HW1)
    try:
        with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
            make_dataset(str(data_dir), size, seed=seed, resolution=32)
    finally:
        os.chdir(cwd)

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(data_dir.iterdir()):
            z.write(p, arcname=p.name)
    return zip_path


def load_zip_to_tensors(zip_path):
    images, labels = [], []
    with zipfile.ZipFile(zip_path) as z:
        image_names = sorted(n for n in z.namelist() if n.endswith(".png"))
        label_names = sorted(n for n in z.namelist() if n.endswith(".npy"))
        for image_name, label_name in zip(image_names, label_names):
            image = np.array(Image.open(z.open(image_name)), dtype=np.uint8)
            label = np.load(z.open(label_name)).reshape(6).astype(np.float32)
            images.append(image)
            labels.append(label)

    x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float().div_(255)
    y = torch.from_numpy(np.stack(labels)).float()
    return x, y


def evaluate_xy(model, x, y, device, batch_size):
    model.eval()
    errors = []
    loss_sum = 0.0
    total = 0
    loader = DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            pred = model(xb)
            target = torch.cat([torch.cos(yb), torch.sin(yb)], dim=1)
            loss = F.mse_loss(pred, target, reduction="sum")
            phi = torch.atan2(pred[:, 6:], pred[:, :6])
            err = phi.sub(yb).detach().cpu().numpy().reshape(-1)
            errors.append(np.abs(minimized_angle_np(err)))
            loss_sum += float(loss.detach().cpu())
            total += yb.numel() * 2
    errors = np.concatenate(errors)
    return loss_sum / total, float(errors.mean()), float(errors.std())


def train_xy(train_size=50000, test_size=5000, epochs=120, batch_size=256, lr=3e-4, patience=25):
    OUT.mkdir(exist_ok=True)
    add_hw1_path()
    from observation_model import ObservationModel

    train_zip = make_dataset_zip("train", train_size, 1234)
    test_zip = make_dataset_zip("test", test_size, 12345)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}", flush=True)
    print(f"train_zip={train_zip}", flush=True)
    print(f"test_zip={test_zip}", flush=True)

    print("loading tensors", flush=True)
    x_train, y_train = load_zip_to_tensors(train_zip)
    x_test, y_test = load_zip_to_tensors(test_zip)
    train_loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    model = ObservationModel(12).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=8
    )

    best_mean = float("inf")
    best_epoch = 0
    best_ckpt = MODEL_HW1 / "checkpoint_xy_best_50000.pt"
    rows = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_total = 0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            pred = model(xb)
            target = torch.cat([torch.cos(yb), torch.sin(yb)], dim=1)
            loss = F.mse_loss(pred, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.detach().cpu()) * yb.numel() * 2
            train_total += yb.numel() * 2

        val_loss, val_mean, val_std = evaluate_xy(model, x_test, y_test, device, batch_size)
        scheduler.step(val_mean)
        train_loss = train_loss_sum / train_total
        lr_now = optimizer.param_groups[0]["lr"]
        improved = val_mean < best_mean
        if improved:
            best_mean = val_mean
            best_epoch = epoch
            torch.save(model.state_dict(), best_ckpt)

        row = {
            "epoch": epoch,
            "train_size": train_size,
            "test_size": test_size,
            "device": str(device),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "error_mean": val_mean,
            "error_std": val_std,
            "best_error_mean": best_mean,
            "best_epoch": best_epoch,
            "lr": lr_now,
            "checkpoint": str(best_ckpt),
        }
        rows.append(row)
        print(
            f"epoch={epoch:03d} train_loss={train_loss:.6f} "
            f"val_mean={val_mean:.6f} val_std={val_std:.6f} "
            f"best={best_mean:.6f}@{best_epoch} lr={lr_now:.2e}"
            f"{' *' if improved else ''}",
            flush=True,
        )

        progress_path = OUT / "hw1_xy_50000_training_log.csv"
        with progress_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerows(rows)

        if epoch - best_epoch >= patience:
            print(f"early stopping: no improvement for {patience} epochs", flush=True)
            break
        if best_mean <= 0.07 and epoch >= 80:
            print("target reached after minimum epoch budget", flush=True)
            break

    summary_path = OUT / "hw1_xy_50000_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "mode",
            "epochs_run",
            "train_size",
            "test_size",
            "device",
            "best_error_mean",
            "best_epoch",
            "checkpoint",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(
            {
                "mode": "xy",
                "epochs_run": rows[-1]["epoch"],
                "train_size": train_size,
                "test_size": test_size,
                "device": str(device),
                "best_error_mean": best_mean,
                "best_epoch": best_epoch,
                "checkpoint": str(best_ckpt),
            }
        )
    return summary_path


if __name__ == "__main__":
    train_xy()
