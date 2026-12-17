import argparse
import contextlib
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import (CIFAR100_MEAN, CIFAR100_STD, NormalizedExport, ResNetSE,
                   export_torchscript, fuse_conv_bn)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=str, default='/data/train.npz')
    p.add_argument('--out-dir', type=str, default='/out')
    p.add_argument('--epochs', type=int, default=120)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--lr', type=float, default=0.2)
    p.add_argument('--momentum', type=float, default=0.9)
    p.add_argument('--weight-decay', type=float, default=5e-4)
    p.add_argument('--label-smoothing', type=float, default=0.1)
    p.add_argument('--warmup-epochs', type=float, default=5.0)
    p.add_argument('--min-lr-factor', type=float, default=0.0)
    p.add_argument('--grad-clip', type=float, default=0.0)
    p.add_argument('--width', type=int, default=36)
    p.add_argument('--blocks', type=int, nargs='+', default=[2, 2, 2, 2])
    p.add_argument('--dropout', type=float, default=0.15)
    p.add_argument('--no-se', action='store_true')
    p.add_argument('--cutout', type=int, default=8)
    p.add_argument('--pad', type=int, default=4)
    p.add_argument('--hflip', type=float, default=0.5)
    p.add_argument('--val-per-class', type=int, default=20)
    p.add_argument('--split-seed', type=int, default=0)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--eval-every', type=int, default=500)
    p.add_argument('--select', type=str, default='loss', choices=['loss', 'acc'])
    p.add_argument('--num-workers', type=int, default=6)
    p.add_argument('--amp', dest='amp', action='store_true')
    p.add_argument('--no-amp', dest='amp', action='store_false')
    p.set_defaults(amp=True)
    return p.parse_args()


def load_split(data_path, val_per_class, split_seed):
    d = np.load(data_path)
    images = d['images']
    labels = np.asarray(d['labels']).astype(np.int64)
    if images.ndim == 4 and images.shape[-1] == 3:
        arr = np.ascontiguousarray(images.transpose(0, 3, 1, 2))
    else:
        arr = np.ascontiguousarray(images)
    x = torch.from_numpy(arr)
    y = torch.from_numpy(labels)
    if val_per_class and val_per_class > 0:
        rng = np.random.default_rng(split_seed)
        val_list = []
        for c in range(int(labels.max()) + 1):
            idx = np.where(labels == c)[0]
            if len(idx) == 0:
                continue
            perm = rng.permutation(idx)
            val_list.append(perm[:val_per_class])
        if val_list:
            val_idx = np.sort(np.concatenate(val_list)).astype(np.int64)
        else:
            val_idx = np.array([], dtype=np.int64)
        mask = np.zeros(len(labels), dtype=bool)
        mask[val_idx] = True
        train_idx = np.where(~mask)[0].astype(np.int64)
    else:
        train_idx = np.arange(len(labels), dtype=np.int64)
        val_idx = np.array([], dtype=np.int64)
    return x, y, train_idx, val_idx


class IndexedTensorDataset(Dataset):
    def __init__(self, x, y, indices):
        self.x = x
        self.y = y
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self):
        return int(len(self.indices))

    def __getitem__(self, i):
        j = int(self.indices[i])
        return self.x[j], int(self.y[j].item())


class TrainCollate:
    def __init__(self, pad, cutout, hflip, mean, std):
        self.pad = int(pad)
        self.cutout = int(cutout)
        self.hflip = float(hflip)
        self.mean = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)

    def __call__(self, batch):
        xs = torch.stack([b[0] for b in batch], dim=0)
        ys = torch.tensor([b[1] for b in batch], dtype=torch.long)
        x = xs.float().mul_(1.0 / 255.0)
        if self.pad > 0:
            p = self.pad
            xp = F.pad(x, (p, p, p, p), mode='reflect')
            B = xp.size(0)
            oy = torch.randint(0, 2 * p + 1, (B,))
            ox = torch.randint(0, 2 * p + 1, (B,))
            out = torch.empty_like(x)
            for i in range(B):
                out[i] = xp[i, :, oy[i]:oy[i] + 32, ox[i]:ox[i] + 32]
            x = out
        if self.hflip > 0:
            flip = torch.rand(x.size(0)) < self.hflip
            if bool(flip.any()):
                x[flip] = x[flip].flip(-1)
        x = (x - self.mean) / self.std
        if self.cutout > 0:
            c = self.cutout
            half = c // 2
            for i in range(x.size(0)):
                if torch.rand(()).item() < 0.5:
                    cy = int(torch.randint(0, 32, ()).item())
                    cx = int(torch.randint(0, 32, ()).item())
                    y0 = max(0, cy - half)
                    y1 = min(32, cy + c - half)
                    x0 = max(0, cx - half)
                    x1 = min(32, cx + c - half)
                    x[i, :, y0:y1, x0:x1] = 0.0
        return x, ys


def build_val_loader(x, y, val_idx, mean, std, batch_size=500, num_workers=0, pin_memory=False):
    if len(val_idx) == 0:
        return None
    xs = x[val_idx].float().div(255.0)
    mean_t = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
    xs = (xs - mean_t) / std_t
    ys = y[val_idx].clone()
    ds = TensorDataset(xs, ys)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)


def amp_autocast(enabled):
    if enabled:
        return torch.autocast(device_type='cuda', dtype=torch.float16)
    return contextlib.nullcontext()


@torch.no_grad()
def evaluate(model, loader, device, use_amp):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total = 0
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        with amp_autocast(use_amp):
            logits = model(xb)
        logits = logits.float()
        total_loss += float(F.cross_entropy(logits, yb, reduction='sum').item())
        total_correct += int((logits.argmax(dim=1) == yb).sum().item())
        total += int(yb.numel())
    model.train()
    if total == 0:
        return float('nan'), 0.0
    return total_loss / total, total_correct / total


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    use_amp = bool(args.amp and device.type == 'cuda')

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    x, y, train_idx, val_idx = load_split(args.data, args.val_per_class, args.split_seed)
    n_train = int(len(train_idx))
    n_val = int(len(val_idx))
    print(f'[data] total {int(len(y))} train {n_train} val {n_val} device {device} amp {use_amp}', flush=True)

    mean, std = CIFAR100_MEAN, CIFAR100_STD
    train_ds = IndexedTensorDataset(x, y, train_idx)
    collate = TrainCollate(args.pad, args.cutout, args.hflip, mean, std)
    nw = max(0, int(args.num_workers))
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False,
        num_workers=nw, collate_fn=collate, pin_memory=(device.type == 'cuda'),
        persistent_workers=(nw > 0),
    )
    val_loader = build_val_loader(x, y, val_idx, mean, std, batch_size=500,
                                  num_workers=(2 if device.type == 'cuda' else 0),
                                  pin_memory=(device.type == 'cuda'))

    model = ResNetSE(width=args.width, num_classes=100, blocks=tuple(args.blocks),
                     dropout=args.dropout, use_se=not args.no_se).to(device)
    n_params = int(sum(p.numel() for p in model.parameters()))
    print(f'[model] ResNetSE width {args.width} blocks {tuple(args.blocks)} params {n_params}', flush=True)

    bn_ids = set()
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            for p in m.parameters(recurse=False):
                bn_ids.add(id(p))
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if id(p) in bn_ids or p.ndim <= 1:
            no_decay.append(p)
        else:
            decay.append(p)
    optimizer = torch.optim.SGD(
        [
            {'params': decay, 'weight_decay': args.weight_decay},
            {'params': no_decay, 'weight_decay': 0.0},
        ],
        lr=args.lr, momentum=args.momentum, nesterov=True,
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    try:
        scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    epochs = int(args.epochs)
    steps_per_epoch = int(math.ceil(n_train / float(args.batch_size))) if n_train > 0 else 0
    total_steps = epochs * steps_per_epoch
    warmup_steps = int(round(args.warmup_epochs * steps_per_epoch))

    def lr_factor(step):
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if total_steps <= warmup_steps:
            return 1.0
        prog = (step - warmup_steps) / float(total_steps - warmup_steps)
        prog = min(max(prog, 0.0), 1.0)
        return args.min_lr_factor + (1.0 - args.min_lr_factor) * 0.5 * (1.0 + math.cos(math.pi * prog))

    internal_checks = 0
    best_metric = None
    best_state = None
    best_step = 0
    best_epoch = 0
    best_val_loss = float('inf')
    best_val_acc = 0.0
    max_val_acc = 0.0
    eval_log = []
    train_log = []
    global_step = 0
    lr_now = float(args.lr)
    t_start = time.time()

    def consider(val_loss, val_acc, step, epoch):
        nonlocal internal_checks, best_metric, best_state, best_step, best_epoch
        nonlocal best_val_loss, best_val_acc, max_val_acc
        internal_checks += 1
        max_val_acc = max(max_val_acc, val_acc)
        if args.select == 'loss':
            metric = val_loss
            better = (best_metric is None) or (metric < best_metric)
        else:
            metric = val_acc
            better = (best_metric is None) or (metric > best_metric)
        eval_log.append({'step': int(step), 'epoch': int(epoch), 'val_loss': round(float(val_loss), 6),
                         'val_acc': round(float(val_acc), 6), 'elapsed': round(time.time() - t_start, 1)})
        flag = ''
        if better:
            best_metric = float(metric)
            best_step = int(step)
            best_epoch = int(epoch)
            best_val_loss = float(val_loss)
            best_val_acc = float(val_acc)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            flag = ' *'
        print(f'[eval] step {int(step)} epoch {int(epoch)} val_loss {val_loss:.5f} val_acc {val_acc:.4f}{flag}', flush=True)

    for epoch in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        run_loss = 0.0
        run_correct = 0
        run_total = 0
        for xb, yb in train_loader:
            global_step += 1
            lr_now = args.lr * lr_factor(global_step - 1)
            for g in optimizer.param_groups:
                g['lr'] = lr_now
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            with amp_autocast(use_amp):
                logits = model(xb)
                loss = criterion(logits, yb)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if args.grad_clip and args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            with torch.no_grad():
                run_loss += float(loss.item()) * int(yb.numel())
                run_correct += int((logits.detach().argmax(dim=1) == yb).sum().item())
                run_total += int(yb.numel())
            if val_loader is not None and args.eval_every > 0 and global_step % args.eval_every == 0:
                vl, va = evaluate(model, val_loader, device, use_amp)
                consider(vl, va, global_step, epoch)
        train_loss = run_loss / max(1, run_total)
        train_acc = run_correct / max(1, run_total)
        dt = time.time() - t_ep
        train_log.append({'epoch': epoch, 'step': int(global_step), 'lr': round(float(lr_now), 6),
                          'train_loss': round(train_loss, 5), 'train_acc': round(train_acc, 5),
                          'epoch_seconds': round(dt, 2)})
        print(f'[train] epoch {epoch}/{epochs} step {global_step} lr {lr_now:.4f} '
              f'train_loss {train_loss:.4f} train_acc {train_acc:.4f} {dt:.1f}s', flush=True)

    if val_loader is not None and (args.eval_every <= 0 or (global_step % args.eval_every != 0) or global_step == 0):
        vl, va = evaluate(model, val_loader, device, use_amp)
        consider(vl, va, global_step, epochs)

    train_seconds = time.time() - t_start

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_step = int(global_step)
        best_epoch = int(epochs)

    model_cpu = ResNetSE(width=args.width, num_classes=100, blocks=tuple(args.blocks),
                         dropout=args.dropout, use_se=not args.no_se)
    model_cpu.load_state_dict(best_state)
    ts_path = out_dir / 'model.ts'
    export_torchscript(model_cpu, ts_path, mean, std)

    ts_val_acc = None
    ts_max_diff = None
    try:
        traced = torch.jit.load(str(ts_path), map_location='cpu')
        traced.eval()
        if n_val > 0:
            raw = x[val_idx].float().div(255.0)
            vlabels = y[val_idx]
            wrapper = NormalizedExport(fuse_conv_bn(model_cpu), mean, std).eval()
            with torch.no_grad():
                k = min(64, n_val)
                ref = wrapper(raw[:k])
                out = traced(raw[:k])
                ts_max_diff = float((ref - out).abs().max().item())
                correct = 0
                total = 0
                for s in range(0, n_val, 500):
                    xb = raw[s:s + 500]
                    yb = vlabels[s:s + 500]
                    logits = traced(xb)
                    if not bool(torch.isfinite(logits).all()):
                        raise RuntimeError('non-finite logits in exported model')
                    correct += int((logits.argmax(dim=1) == yb).sum().item())
                    total += int(yb.numel())
                ts_val_acc = float(correct) / float(max(1, total))
        else:
            out = traced(torch.rand(2, 3, 32, 32))
            if tuple(out.shape) != (2, 100) or not bool(torch.isfinite(out).all()):
                raise RuntimeError('bad output from exported model')
    except Exception as e:
        print(f'[warn] torchscript verification issue: {e}', flush=True)

    torch.save({
        'state_dict': best_state,
        'config': {'width': int(args.width), 'blocks': [int(b) for b in args.blocks],
                   'dropout': float(args.dropout), 'use_se': not bool(args.no_se), 'num_classes': 100},
        'mean': list(mean),
        'std': list(std),
        'val_acc': float(best_val_acc),
        'val_loss': float(best_val_loss),
        'selected_step': int(best_step),
        'selected_epoch': int(best_epoch),
    }, out_dir / 'checkpoint.pt')

    def write_csv(path, rows):
        if not rows:
            return
        with open(path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            for r in rows:
                w.writerow(r)

    write_csv(out_dir / 'train_log.csv', train_log)
    write_csv(out_dir / 'eval_log.csv', eval_log)

    if val_loader is None:
        best_val_loss_out = None
        best_val_acc_out = None
        max_val_acc_out = None
    else:
        best_val_loss_out = float(best_val_loss)
        best_val_acc_out = float(best_val_acc)
        max_val_acc_out = float(max_val_acc)

    metrics = {
        'val_acc': best_val_acc_out,
        'best_val_acc': best_val_acc_out,
        'val_loss': best_val_loss_out,
        'best_val_loss': best_val_loss_out,
        'max_val_acc': max_val_acc_out,
        'params': n_params,
        'train_seconds': round(train_seconds, 2),
        'epochs': epochs,
        'steps_total': int(global_step),
        'internal_checks': int(internal_checks),
        'selected_step': int(best_step),
        'selected_epoch': int(best_epoch),
        'selection_metric': args.select,
        'best_selection_metric': best_metric,
        'ts_val_acc': ts_val_acc,
        'ts_max_abs_diff': ts_max_diff,
        'n_train': n_train,
        'n_val': n_val,
        'batch_size': int(args.batch_size),
        'lr': float(args.lr),
        'weight_decay': float(args.weight_decay),
        'seed': int(args.seed),
        'split_seed': int(args.split_seed),
        'val_per_class': int(args.val_per_class),
        'torch_version': torch.__version__,
        'device': str(device),
        'config': vars(args),
    }
    (out_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    print(f'DONE selected_epoch {best_epoch} step {best_step} val_loss {best_val_loss_out} '
          f'val_acc {best_val_acc_out} max_val_acc {max_val_acc_out} ts_val_acc {ts_val_acc} '
          f'seconds {train_seconds:.1f}', flush=True)


if __name__ == '__main__':
    main()
