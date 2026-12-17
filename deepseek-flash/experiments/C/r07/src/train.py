import argparse
import copy
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import ResNetCIFAR
from pool import load_pool

NUM_CLASSES = 100


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', type=str, default='/data')
    p.add_argument('--out-dir', type=str, default='/out')
    p.add_argument('--epochs', type=int, default=150)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--width', type=int, default=64)
    p.add_argument('--blocks', type=int, default=2)
    p.add_argument('--dropout', type=float, default=0.0)
    p.add_argument('--lr', type=float, default=0.1)
    p.add_argument('--wd', type=float, default=5e-4)
    p.add_argument('--momentum', type=float, default=0.9)
    p.add_argument('--warmup-epochs', type=float, default=5.0)
    p.add_argument('--label-smoothing', type=float, default=0.1)
    p.add_argument('--cutout', type=int, default=8)
    p.add_argument('--cutout-p', type=float, default=0.5)
    p.add_argument('--crop-pad', type=int, default=4)
    p.add_argument('--mixup-alpha', type=float, default=0.8)
    p.add_argument('--cutmix-alpha', type=float, default=1.0)
    p.add_argument('--mix-prob', type=float, default=0.4)
    p.add_argument('--ema-decay', type=float, default=0.999)
    p.add_argument('--val-per-class', type=int, default=20)
    p.add_argument('--eval-every', type=int, default=1000)
    p.add_argument('--select', type=str, default='acc', choices=['loss', 'acc'])
    p.add_argument('--tta', type=int, default=1)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--split-seed', type=int, default=0)
    p.add_argument('--amp', type=int, default=1)
    p.add_argument('--channels-last', type=int, default=1)
    p.add_argument('--smoke', type=int, default=0)
    return p.parse_args(argv)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class FlipTTA(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return 0.5 * (self.m(x) + self.m(torch.flip(x, dims=[-1])))


def random_crop(x, pad):
    if pad <= 0:
        return x
    B, C, H, W = x.shape
    xp = F.pad(x, (pad, pad, pad, pad), mode='reflect')
    Hp, Wp = H + 2 * pad, W + 2 * pad
    oh = torch.randint(0, 2 * pad + 1, (B,), device=x.device)
    ow = torch.randint(0, 2 * pad + 1, (B,), device=x.device)
    ar = torch.arange(H, device=x.device)
    ys = oh[:, None] + ar[None, :]
    xs = ow[:, None] + ar[None, :]
    idx = (ys[:, :, None] * Wp + xs[:, None, :]).reshape(B, 1, H * W).expand(B, C, H * W)
    flat = xp.reshape(B, C, Hp * Wp)
    out = torch.gather(flat, 2, idx).reshape(B, C, H, W)
    return out


def cutout(x, size, p):
    if size <= 0 or p <= 0:
        return x
    B, C, H, W = x.shape
    half = size // 2
    apply = torch.rand(B, device=x.device) < p
    cy = torch.randint(0, H, (B,), device=x.device)
    cx = torch.randint(0, W, (B,), device=x.device)
    gy = torch.arange(H, device=x.device)[None, :]
    gx = torch.arange(W, device=x.device)[None, :]
    my = (gy >= (cy[:, None] - half)) & (gy < (cy[:, None] - half + size))
    mx = (gx >= (cx[:, None] - half)) & (gx < (cx[:, None] - half + size))
    mask = (my[:, :, None] & mx[:, None, :]) & apply[:, None, None]
    return x.masked_fill(mask[:, None, :, :], 0.0)


def mix_batch(x, y, args):
    B = x.shape[0]
    eps = float(args.label_smoothing)
    oh = F.one_hot(y, NUM_CLASSES).float()
    t = oh * (1.0 - eps) + eps / NUM_CLASSES
    if args.mix_prob <= 0 or float(torch.rand(1).item()) >= float(args.mix_prob):
        return x, t
    perm = torch.randperm(B, device=x.device)
    x2 = x[perm]
    t2 = t[perm]
    use_mixup = float(torch.rand(1).item()) < 0.5
    if use_mixup and args.mixup_alpha > 0:
        lam = float(np.random.beta(args.mixup_alpha, args.mixup_alpha))
        return x * lam + x2 * (1.0 - lam), t * lam + t2 * (1.0 - lam)
    if args.cutmix_alpha > 0:
        lam = float(np.random.beta(args.cutmix_alpha, args.cutmix_alpha))
        H, W = x.shape[2], x.shape[3]
        cut_rat = math.sqrt(max(0.0, 1.0 - lam))
        cw = max(1, int(round(W * cut_rat)))
        ch = max(1, int(round(H * cut_rat)))
        cx = int(torch.randint(0, W, (1,), device=x.device).item())
        cy = int(torch.randint(0, H, (1,), device=x.device).item())
        x0 = max(0, cx - cw // 2)
        x1 = min(W, x0 + cw)
        y0 = max(0, cy - ch // 2)
        y1 = min(H, y0 + ch)
        lam_eff = 1.0 - float((x1 - x0) * (y1 - y0)) / float(H * W)
        xm = x.clone()
        xm[:, :, y0:y1, x0:x1] = x2[:, :, y0:y1, x0:x1]
        return xm, t * lam_eff + t2 * (1.0 - lam_eff)
    return x, t


@torch.no_grad()
def update_ema(ema_m, m, decay):
    for pe, p in zip(ema_m.parameters(), m.parameters()):
        pe.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for be, b in zip(ema_m.buffers(), m.buffers()):
        be.data.copy_(b.data)


@torch.no_grad()
def evaluate(m, x_all, y_all, device, batch_size, args, tta=False):
    m.eval()
    n = int(x_all.shape[0])
    tot_loss = 0.0
    tot_corr = 0
    for i in range(0, n, batch_size):
        xb = x_all[i:i + batch_size].to(device).float().div_(255.0)
        yb = y_all[i:i + batch_size].to(device)
        if args.channels_last:
            xb = xb.contiguous(memory_format=torch.channels_last)
        logits = m(xb)
        if tta:
            logits = 0.5 * (logits + m(xb.flip(-1)))
        logits = logits.float()
        loss = F.cross_entropy(logits, yb, label_smoothing=float(args.label_smoothing), reduction='sum')
        tot_loss += float(loss.item())
        tot_corr += int((logits.argmax(1) == yb).sum().item())
    return tot_loss / max(1, n), tot_corr / max(1, n)


def main():
    args = get_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True

    if args.smoke:
        g = torch.Generator().manual_seed(0)
        tr_x = torch.randint(0, 256, (64, 3, 32, 32), dtype=torch.uint8, generator=g)
        tr_y = torch.randint(0, NUM_CLASSES, (64,), generator=g)
        va_x = torch.randint(0, 256, (32, 3, 32, 32), dtype=torch.uint8, generator=g)
        va_y = torch.randint(0, NUM_CLASSES, (32,), generator=g)
        args.epochs = 1
        args.batch_size = 16
        args.eval_every = 2
        args.warmup_epochs = 0.2
        args.val_per_class = 0
    else:
        tr_x, tr_y, va_x, va_y = load_pool(args.data_dir, out_dir, args.val_per_class, args.split_seed)

    model = ResNetCIFAR(num_classes=NUM_CLASSES, width=args.width, blocks=args.blocks, dropout=args.dropout).to(device)
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in model.parameters())
    ema = copy.deepcopy(model)
    ema.eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum,
                                nesterov=True, weight_decay=args.wd)
    B = args.batch_size
    steps_per_epoch = max(1, len(tr_x) // B)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(round(args.warmup_epochs * steps_per_epoch))
    amp_on = bool(args.amp) and device.type == 'cuda'

    def lr_at(s):
        if s < warmup_steps:
            return args.lr * float(s + 1) / float(max(1, warmup_steps))
        prog = float(s - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * args.lr * (1.0 + math.cos(math.pi * min(1.0, prog)))

    best = {'acc': -1.0, 'loss': 1e9, 'step': 0, 'epoch': 0.0}
    best_state = None
    internal_checks = 0
    step = 0
    log_rows = []
    t0 = time.time()
    print('START device=%s params=%d steps_per_epoch=%d total_steps=%d width=%d blocks=%d mix_prob=%.2f tta=%d' % (
        device, n_params, steps_per_epoch, total_steps, args.width, args.blocks, args.mix_prob, args.tta), flush=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(tr_x))
        run_loss = 0.0
        run_corr = 0
        run_cnt = 0
        for bi in range(steps_per_epoch):
            idx = perm[bi * B:(bi + 1) * B]
            xb = tr_x[idx].to(device).float().div_(255.0)
            yb = tr_y[idx].to(device)
            xb = random_crop(xb, args.crop_pad)
            fm = torch.rand(xb.shape[0], device=device) < 0.5
            if bool(fm.any().item()):
                xb[fm] = xb[fm].flip(-1)
            xb = cutout(xb, args.cutout, args.cutout_p)
            xb, soft = mix_batch(xb, yb, args)
            if args.channels_last:
                xb = xb.contiguous(memory_format=torch.channels_last)
            lr = lr_at(step)
            for g in optimizer.param_groups:
                g['lr'] = lr
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
                logits = model(xb)
                loss = -(soft * F.log_softmax(logits.float(), dim=1)).sum(dim=1).mean()
            loss.backward()
            optimizer.step()
            step += 1
            decay = min(args.ema_decay, (1.0 + step) / (10.0 + step))
            update_ema(ema, model, decay)
            with torch.no_grad():
                run_loss += float(loss.item()) * xb.shape[0]
                run_corr += int((logits.detach().float().argmax(1) == yb).sum().item())
                run_cnt += xb.shape[0]
            if step % args.eval_every == 0 or step == total_steps:
                va_loss, va_acc = evaluate(ema, va_x, va_y, device, 256, args, tta=False)
                internal_checks += 1
                ep = float(step) / float(steps_per_epoch)
                log_rows.append([step, round(ep, 2), round(run_loss / max(1, run_cnt), 4),
                                 round(run_corr / max(1, run_cnt), 4), round(va_loss, 4), round(va_acc, 4), round(lr, 6)])
                if args.select == 'loss':
                    better = (va_loss < best['loss'] - 1e-12) or (abs(va_loss - best['loss']) <= 1e-12 and va_acc > best['acc'])
                else:
                    better = (va_acc > best['acc'] + 1e-12) or (abs(va_acc - best['acc']) <= 1e-12 and va_loss < best['loss'])
                if better:
                    best = {'acc': float(va_acc), 'loss': float(va_loss), 'step': int(step), 'epoch': float(ep)}
                    best_state = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}
                print('EVAL step=%d epoch=%.2f train_loss=%.4f train_acc=%.4f ema_loss=%.4f ema_acc=%.4f best_acc=%.4f best_step=%d lr=%.4f' % (
                    step, ep, run_loss / max(1, run_cnt), run_corr / max(1, run_cnt), va_loss, va_acc, best['acc'], best['step'], lr), flush=True)
                run_loss = 0.0
                run_corr = 0
                run_cnt = 0

    train_seconds = time.time() - t0
    ema.load_state_dict(best_state)
    ema.eval()
    base_loss, base_acc = evaluate(ema, va_x, va_y, device, 256, args, tta=False)
    use_tta = False
    tta_loss, tta_acc = float(base_loss), float(base_acc)
    if args.tta:
        tta_loss, tta_acc = evaluate(ema, va_x, va_y, device, 256, args, tta=True)
        use_tta = bool(tta_acc > base_acc)
    if args.smoke:
        use_tta = True
    final_acc = float(tta_acc) if use_tta else float(base_acc)
    print('FINAL base_acc=%.4f tta_acc=%.4f use_tta=%s best_step=%d best_ema_acc=%.4f' % (
        base_acc, tta_acc, use_tta, best['step'], best['acc']), flush=True)

    export_mod = FlipTTA(ema) if use_tta else ema
    export_mod = export_mod.to('cpu').to(memory_format=torch.contiguous_format).eval()
    ex = torch.randn(4, 3, 32, 32)
    with torch.no_grad():
        ref = export_mod(ex)
    traced = torch.jit.trace(export_mod, ex)
    with torch.no_grad():
        out_tr = traced(ex)
        max_diff = float((out_tr - ref).abs().max().item())
        ok_finite = bool(torch.isfinite(out_tr).all().item())
        out_b3 = traced(torch.randn(3, 3, 32, 32))
        out_rand = traced(torch.rand(5, 3, 32, 32))
    ok_shape = bool(tuple(out_b3.shape) == (3, NUM_CLASSES) and tuple(out_rand.shape) == (5, NUM_CLASSES))
    ts_path = out_dir / 'model.ts'
    traced.save(str(ts_path))
    ts_bytes = int(ts_path.stat().st_size)
    loaded = torch.jit.load(str(ts_path))
    with torch.no_grad():
        out_ld = loaded(ex)
    max_diff_load = float((out_ld - ref).abs().max().item())

    csv_path = out_dir / 'train_log.csv'
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['step', 'epoch', 'train_loss', 'train_acc', 'ema_loss', 'ema_acc', 'lr'])
        w.writerows(log_rows)

    metrics = {
        'epochs': int(args.epochs),
        'planned_epochs': int(args.epochs),
        'internal_checks': int(internal_checks),
        'optimizer_steps': int(step),
        'selected_step': int(best['step']),
        'selected_epoch': round(float(best['epoch']), 2),
        'internal_loss': round(float(best['loss']), 4),
        'internal_acc': round(float(best['acc']), 4),
        'final_internal_loss': round(float(tta_loss if use_tta else base_loss), 4),
        'final_internal_acc': round(final_acc, 4),
        'tta': {'evaluated': bool(args.tta), 'base_acc': round(float(base_acc), 4),
                'tta_acc': round(float(tta_acc), 4), 'used': bool(use_tta)},
        'selected_kind': 'ema',
        'params': int(n_params),
        'train_seconds': round(float(train_seconds), 2),
        'seed': int(args.seed),
        'split_seed': int(args.split_seed),
        'val_per_class': int(args.val_per_class),
        'selection_rule': 'ema_' + args.select,
        'config': vars(args),
        'export': {'path': str(ts_path), 'bytes': ts_bytes, 'max_abs_diff': max_diff,
                   'max_abs_diff_reload': max_diff_load, 'finite': ok_finite, 'dynamic_batch_ok': ok_shape},
    }
    (out_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    print('DONE ' + json.dumps({k: metrics[k] for k in ('epochs', 'internal_checks', 'optimizer_steps', 'selected_step',
          'selected_epoch', 'internal_loss', 'internal_acc', 'final_internal_acc', 'params', 'train_seconds')}), flush=True)


if __name__ == '__main__':
    main()
