'''Train CIFAR-100 classifier from /data/train.npz and export CPU TorchScript.'''
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from model import ResNetCIFAR, NormalizedModel
from pool import load_pool

MEAN = (0.5071, 0.4867, 0.4408)
STD = (0.2675, 0.2565, 0.2761)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--data-dir', default='/data')
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--lr', type=float, default=0.1)
    ap.add_argument('--wd', type=float, default=5e-4)
    ap.add_argument('--warmup-epochs', type=int, default=5)
    ap.add_argument('--label-smoothing', type=float, default=0.1)
    ap.add_argument('--cutout', type=int, default=8)
    ap.add_argument('--cutout-p', type=float, default=0.5)
    ap.add_argument('--dropout', type=float, default=0.0)
    ap.add_argument('--width', type=int, default=48)
    ap.add_argument('--ema-decay', type=float, default=0.999)
    ap.add_argument('--val-per-class', type=int, default=20)
    ap.add_argument('--eval-every', type=int, default=1000)
    ap.add_argument('--select', choices=['loss', 'acc'], default='acc')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--split-seed', type=int, default=0)
    return ap.parse_args()


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def lr_at(step, total_steps, warmup_steps, base_lr):
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    t = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * t))


class ModelEMA:
    def __init__(self, model, decay=0.999):
        self.decay = float(decay)
        self.shadow = {k: v.detach().clone().float()
                       for k, v in model.state_dict().items() if v.is_floating_point()}

    @torch.no_grad()
    def update(self, model):
        d = self.decay
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)

    def state_for(self, model):
        sd = {}
        for k, v in model.state_dict().items():
            if k in self.shadow:
                sd[k] = self.shadow[k].to(device=v.device, dtype=v.dtype).clone()
            else:
                sd[k] = v.clone()
        return sd


def augment_batch(x_uint8, device, cutout_size=8, cutout_p=0.5, pad=4):
    x = x_uint8.to(device=device, non_blocking=True).float().mul_(1.0 / 255.0)
    B, C, H, W = x.shape
    xp = F.pad(x, (pad, pad, pad, pad), mode='reflect')
    ys = torch.randint(0, 2 * pad + 1, (B,), device=device)
    xs = torch.randint(0, 2 * pad + 1, (B,), device=device)
    ar = torch.arange(H, device=device)
    rows = ys.view(B, 1) + ar.view(1, H)
    cols = xs.view(B, 1) + ar.view(1, W)
    idx = rows.view(B, H, 1) * (W + 2 * pad) + cols.view(B, 1, W)
    flat = xp.reshape(B, C, (H + 2 * pad) * (W + 2 * pad))
    x = torch.gather(flat, 2, idx.reshape(B, 1, H * W).expand(B, C, H * W)).reshape(B, C, H, W)
    flip = torch.rand(B, device=device) < 0.5
    if bool(flip.any()):
        x = torch.where(flip.view(B, 1, 1, 1), torch.flip(x, [-1]), x)
    mean = torch.tensor(MEAN, device=device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device, dtype=x.dtype).view(1, 3, 1, 1)
    x = (x - mean) / std
    if cutout_size and cutout_size > 0:
        half = cutout_size // 2
        cy = torch.randint(0, H, (B, 1, 1), device=device)
        cx = torch.randint(0, W, (B, 1, 1), device=device)
        yy = torch.arange(H, device=device).view(1, H, 1)
        xx = torch.arange(W, device=device).view(1, 1, W)
        dy = yy - cy
        dx = xx - cx
        m = (dy >= -half) & (dy < half) & (dx >= -half) & (dx < half)
        use = torch.rand(B, 1, 1, device=device) < cutout_p
        m = (m & use).unsqueeze(1)
        x = x.masked_fill(m, 0.0)
    return x


@torch.no_grad()
def evaluate(model, x_val, y_val, device, batch_size=500):
    model.eval()
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    n = int(x_val.shape[0])
    total_loss = 0.0
    correct = 0
    for i in range(0, n, batch_size):
        xb = x_val[i:i + batch_size].to(device, non_blocking=True).float().div_(255.0)
        xb = (xb - mean) / std
        yb = y_val[i:i + batch_size].to(device, non_blocking=True)
        logits = model(xb)
        total_loss += float(F.cross_entropy(logits, yb, reduction='sum').item())
        correct += int((logits.argmax(1) == yb).sum().item())
    return total_loss / n, correct / float(n), correct


def export_torchscript(model, path, mean=MEAN, std=STD):
    model = model.eval().cpu()
    wrapped = NormalizedModel(model, mean, std).eval()
    example = torch.rand(2, 3, 32, 32)
    with torch.no_grad():
        traced = torch.jit.trace(wrapped, example, check_trace=False)
    path = str(path)
    last_err = None
    for attempt in ('freeze', 'plain'):
        try:
            obj = torch.jit.freeze(traced) if attempt == 'freeze' else traced
            obj.save(path)
            loaded = torch.jit.load(path, map_location='cpu')
            loaded.eval()
            with torch.no_grad():
                a = wrapped(example)
                b = loaded(example)
                ex4 = torch.rand(4, 3, 32, 32)
                c = loaded(ex4)
            md = float((a - b).abs().max().item())
            if (not bool(torch.isfinite(b).all().item())) or md > 1e-4 or tuple(c.shape) != (4, 100):
                raise RuntimeError('verify failed maxdiff=%s shape=%s' % (md, tuple(c.shape)))
            print('EXPORT ok attempt=%s path=%s bytes=%d maxdiff=%.2e' % (attempt, path, os.path.getsize(path), md), flush=True)
            return
        except Exception as e:
            last_err = e
            print('EXPORT attempt=%s failed err=%r' % (attempt, e), flush=True)
    raise RuntimeError('export failed: %r' % (last_err,))


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = True
    if hasattr(torch, 'set_float32_matmul_precision'):
        torch.set_float32_matmul_precision('high')

    t_start = time.time()
    x_tr, y_tr, x_va, y_va = load_pool(args.data_dir, str(out_dir), args.val_per_class, args.split_seed)
    n_train = int(x_tr.shape[0])
    n_val = int(x_va.shape[0])
    print('DATA train=%d val=%d device=%s' % (n_train, n_val, device), flush=True)

    model = ResNetCIFAR(num_classes=100, width=args.width, dropout=args.dropout).to(device)
    eval_model = ResNetCIFAR(num_classes=100, width=args.width, dropout=args.dropout).to(device)
    n_params = count_params(model)
    print('MODEL params=%d' % n_params, flush=True)

    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                                nesterov=True, weight_decay=args.wd)
    ema = ModelEMA(model, args.ema_decay)

    bs = args.batch_size
    steps_per_epoch = (n_train + bs - 1) // bs
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = args.warmup_epochs * steps_per_epoch

    best = dict(best_correct=-1, best_loss=float('inf'), selected_step=-1,
                selected_epoch=0.0, internal_loss=None, internal_acc=None)
    best_state = None
    checks = 0
    step = 0
    last_eval_step = -10 ** 9
    log_f = open(out_dir / 'train_log.csv', 'w')
    log_f.write('step,epoch,train_loss,train_acc,ema_loss,ema_acc,raw_loss,raw_acc,lr\n')

    def do_eval(cur_step):
        nonlocal best_state, checks
        checks += 1
        state = ema.state_for(model)
        eval_model.load_state_dict(state, strict=True)
        ema_loss, ema_acc, ema_correct = evaluate(eval_model, x_va, y_va, device)
        raw_loss, raw_acc, raw_correct = evaluate(model, x_va, y_va, device)
        model.train()
        cur_epoch = cur_step / float(steps_per_epoch)
        if args.select == 'acc':
            better = (ema_correct > best['best_correct']) or (
                ema_correct == best['best_correct'] and ema_loss < best['best_loss'])
        else:
            better = ema_loss < best['best_loss']
        if better:
            best['best_correct'] = ema_correct
            best['best_loss'] = ema_loss
            best['selected_step'] = cur_step
            best['selected_epoch'] = round(cur_epoch, 2)
            best['internal_loss'] = round(ema_loss, 5)
            best['internal_acc'] = round(ema_acc, 5)
            best_state = {k: v.detach().cpu().clone() for k, v in eval_model.state_dict().items()}
        print('EVAL step=%d epoch=%.2f ema_loss=%.4f ema_acc=%.4f raw_loss=%.4f raw_acc=%.4f best=%s'
              % (cur_step, cur_epoch, ema_loss, ema_acc, raw_loss, raw_acc, better), flush=True)
        return ema_loss, ema_acc, raw_loss, raw_acc

    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(n_train)
        running_loss = 0.0
        running_correct = 0
        running_n = 0
        for bi in range(steps_per_epoch):
            idx = perm[bi * bs:(bi + 1) * bs]
            xb = augment_batch(x_tr[idx], device, args.cutout, args.cutout_p)
            yb = y_tr[idx].to(device, non_blocking=True)
            lr = lr_at(step, total_steps, warmup_steps, args.lr)
            for pg in optimizer.param_groups:
                pg['lr'] = lr
            logits = model(xb)
            loss = F.cross_entropy(logits, yb, label_smoothing=args.label_smoothing)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            ema.update(model)
            step += 1
            running_loss += float(loss.item()) * int(idx.shape[0])
            running_correct += int((logits.detach().argmax(1) == yb).sum().item())
            running_n += int(idx.shape[0])
            if step % args.eval_every == 0 or step == total_steps:
                ema_loss, ema_acc, raw_loss, raw_acc = do_eval(step)
                last_eval_step = step
                log_f.write('%d,%.2f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.6f\n' % (
                    step, step / float(steps_per_epoch),
                    running_loss / max(1, running_n), running_correct / max(1, running_n),
                    ema_loss, ema_acc, raw_loss, raw_acc, lr))
                log_f.flush()
                running_loss = 0.0
                running_correct = 0
                running_n = 0

    if step != last_eval_step:
        do_eval(step)
    log_f.close()
    print('BEST ' + json.dumps({k: best[k] for k in ('selected_step', 'selected_epoch', 'internal_loss', 'internal_acc')}), flush=True)

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    eval_model.load_state_dict(best_state, strict=True)
    eval_model.eval()
    export_torchscript(eval_model, out_dir / 'model.ts', MEAN, STD)
    torch.save({'state_dict': best_state, 'best': best, 'config': vars(args)}, out_dir / 'checkpoint.pt')
    metrics = dict(
        selected_step=best['selected_step'], selected_epoch=best['selected_epoch'],
        internal_loss=best['internal_loss'], internal_acc=best['internal_acc'],
        epochs=args.epochs, planned_epochs=args.epochs,
        internal_checks=checks, optimizer_steps=step, params=n_params,
        selection_rule='ema_' + args.select, seed=args.seed, split_seed=args.split_seed,
        val_per_class=args.val_per_class,
        train_seconds=round(time.time() - t_start, 2), config=vars(args))
    (out_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    print('DONE ' + json.dumps({k: metrics.get(k) for k in (
        'selected_step', 'selected_epoch', 'internal_loss', 'internal_acc',
        'epochs', 'internal_checks', 'train_seconds', 'params')}), flush=True)


if __name__ == '__main__':
    main()
