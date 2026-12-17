"""Baseline training script for CIFAR-100 (train on train split, monitor val split).

The dataset stays in memory; augmentation runs on GPU so an epoch takes a few seconds.
Everything here is meant to be copied and modified by the agent.
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import NormalizedExport, SmallCNN

MEAN = (0.5071, 0.4867, 0.4408)
STD = (0.2675, 0.2565, 0.2761)


def load_split(path):
    d = np.load(path)
    x = torch.from_numpy(d["images"]).permute(0, 3, 1, 2).contiguous()  # uint8 (N,3,32,32)
    y = torch.from_numpy(d["labels"]).long()
    return x, y


def augment(x_u8, mean_t, std_t, pad=4):
    x = x_u8.float().div_(255.0)
    x = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    b = x.shape[0]
    side = 32 + 2 * pad
    oy = torch.randint(0, 2 * pad + 1, (b,), device=x.device)
    ox = torch.randint(0, 2 * pad + 1, (b,), device=x.device)
    ys = oy[:, None] + torch.arange(32, device=x.device)[None, :]
    xs = ox[:, None] + torch.arange(32, device=x.device)[None, :]
    idx = (ys[:, :, None] * side + xs[:, None, :]).reshape(b, 1, 1024).expand(b, 3, 1024)
    x = torch.gather(x.view(b, 3, side * side), 2, idx).view(b, 3, 32, 32)
    flip = torch.rand(b, device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(-1), x)
    return (x - mean_t) / std_t


@torch.no_grad()
def evaluate(model, x_u8, y, mean_t, std_t, batch_size=512, device="cuda"):
    model.eval()
    correct = 0
    for i in range(0, len(x_u8), batch_size):
        xb = x_u8[i : i + batch_size].to(device).float().div_(255.0)
        xb = (xb - mean_t) / std_t
        yb = y[i : i + batch_size].to(device)
        correct += (model(xb).argmax(1) == yb).sum().item()
    return correct / len(x_u8)


def export_torchscript(model, out_path, mean, std):
    model = NormalizedExport(model, mean, std).cpu().eval()
    example = torch.rand(2, 3, 32, 32)
    with torch.no_grad():
        traced = torch.jit.trace(model, example)
        traced.save(str(out_path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/workspace/data")
    ap.add_argument("--out-dir", default="runs/default")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        # allow running from a host path too
        alt = Path(__file__).resolve().parent.parent / "data"
        if alt.exists():
            data_dir = alt
    train_x, train_y = load_split(data_dir / "train.npz")
    val_x, val_y = load_split(data_dir / "val.npz")
    train_x, train_y = train_x.to(device), train_y.to(device)
    mean_t = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    model = SmallCNN(num_classes=100).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    print(f"device={device} params={n_params} train={len(train_x)} val={len(val_x)}")

    log_path = out_dir / "train_log.csv"
    best_val = 0.0
    t_start = time.time()
    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_acc", "val_acc", "seconds"])
        for epoch in range(1, args.epochs + 1):
            t0 = time.time()
            model.train()
            perm = torch.randperm(len(train_x), device=device)
            total_loss = 0.0
            total_correct = 0
            for i in range(0, len(train_x), args.batch_size):
                idx = perm[i : i + args.batch_size]
                xb = augment(train_x[idx], mean_t, std_t)
                yb = train_y[idx]
                logits = model(xb)
                loss = F.cross_entropy(logits, yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                total_loss += loss.item() * len(idx)
                total_correct += (logits.argmax(1) == yb).sum().item()
            train_loss = total_loss / len(train_x)
            train_acc = total_correct / len(train_x)
            val_acc = evaluate(model, val_x, val_y, mean_t, std_t, device=device)
            best_val = max(best_val, val_acc)
            sec = time.time() - t0
            writer.writerow([epoch, f"{train_loss:.4f}", f"{train_acc:.4f}", f"{val_acc:.4f}", f"{sec:.2f}"])
            f.flush()
            print(f"epoch {epoch:3d}/{args.epochs} loss {train_loss:.4f} train_acc {train_acc:.4f} val_acc {val_acc:.4f} ({sec:.1f}s)")
    train_seconds = time.time() - t_start

    torch.save({"state_dict": model.state_dict(), "config": {"num_classes": 100, "width": 32, "dropout": 0.1}, "mean": MEAN, "std": STD}, out_dir / "checkpoint.pt")
    export_torchscript(model, out_dir / "model.ts", MEAN, STD)
    metrics = {
        "val_acc": val_acc,
        "best_val_acc": best_val,
        "params": n_params,
        "train_seconds": round(train_seconds, 2),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "config": vars(args),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"done: final_val_acc={val_acc:.4f} best_val_acc={best_val:.4f} train_seconds={train_seconds:.1f}")


if __name__ == "__main__":
    main()
