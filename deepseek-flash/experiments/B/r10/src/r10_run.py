#!/usr/bin/env python3
import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

WS = Path('/workspace')


def get_device():
    return torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


def load_val(dev):
    vp = WS / 'runs' / 'r4' / 'val_ids.json'
    if not vp.exists():
        vp = WS / 'runs' / 'r3' / 'val_ids.json'
    ids = [int(i) for i in json.loads(vp.read_text())]
    dp = Path('/data/train.npz')
    if not dp.exists():
        dp = WS / 'data' / 'train.npz'
    d = np.load(dp)
    imgs = d['images'][ids]
    labs = d['labels'][ids].astype(np.int64)
    x = torch.from_numpy(np.ascontiguousarray(imgs)).permute(0, 3, 1, 2).to(torch.float32).div_(255.0)
    y = torch.from_numpy(labs)
    return x.to(dev), y.to(dev)


@torch.no_grad()
def infer(model, x, bs=256):
    outs = []
    for i in range(0, x.shape[0], bs):
        outs.append(model(x[i:i + bs]))
    return torch.cat(outs, dim=0)


def acc_of(logits, y):
    return float((logits.argmax(1) == y).float().mean().item())


@torch.no_grad()
def eval_members(dev):
    x, y = load_val(dev)
    res = {}
    for key in ['r9', 'r4', 'r3']:
        m = torch.jit.load(str(WS / 'runs' / key / 'model.ts'), map_location=dev).eval()
        t0 = time.time()
        lg = infer(m, x).float()
        res[key] = (lg.cpu(), acc_of(lg, y))
        print('[eval] %s acc=%.4f t=%.1fs' % (key, res[key][1], time.time() - t0), flush=True)
        del m
    return res['r9'][0], res['r4'][0], res['r3'][0], y.cpu()


def search(la, l4, l3, y):
    base = acc_of(la, y)
    top2 = torch.topk(la, 2, dim=1).values
    margin = top2[:, 0] - top2[:, 1]
    pairs = [(0.15, 0.0), (0.30, 0.0), (0.0, 0.20), (0.0, 0.40), (0.15, 0.20), (0.25, 0.25)]
    cands = []
    for frac in [0.15, 0.25, 0.35]:
        thr = float(torch.quantile(margin, frac).item())
        gate = (margin < thr).float().unsqueeze(1)
        fact = float(gate.mean().item())
        for wa, wb in pairs:
            blend = la + gate * (wa * (l4 - la) + wb * (l3 - la))
            a = acc_of(blend, y)
            extra = (39.898 if wa > 0.0 else 0.0) + (26.932 if wb > 0.0 else 0.0)
            proj = 2.0 * (115.41 + fact * extra)
            cands.append({'frac': frac, 'thr': thr, 'actual_frac': round(fact, 4), 'wa': wa, 'wb': wb, 'acc': round(a, 5), 'projected_10k_s': round(proj, 1)})
    safe = [c for c in cands if c['projected_10k_s'] <= 260.0]
    pool = safe if safe else sorted(cands, key=lambda c: c['projected_10k_s'])[:2]
    pool = sorted(pool, key=lambda c: (-c['acc'], c['projected_10k_s'], c['wa'] + c['wb']))
    return base, pool[0], pool[:6]


class SelectiveEnsemble(nn.Module):
    def __init__(self, big, aux4, aux3, thr, wa, wb):
        super().__init__()
        self.big = big
        self.aux4 = aux4
        self.aux3 = aux3
        self.thr = float(thr)
        self.wa = float(wa)
        self.wb = float(wb)

    def forward(self, x):
        la = self.big(x)
        top2 = torch.topk(la, 2, dim=1)[0]
        margin = top2[:, 0] - top2[:, 1]
        idx = torch.nonzero(margin < self.thr, as_tuple=False).squeeze(1)
        dummy = torch.zeros(1, dtype=torch.long, device=x.device)
        idx_safe = torch.cat([idx, dummy], dim=0)
        w_real = torch.ones_like(idx, dtype=la.dtype)
        w_dummy = torch.zeros(1, dtype=la.dtype, device=x.device)
        w_safe = torch.cat([w_real, w_dummy], dim=0).unsqueeze(1)
        la_sel = torch.index_select(la, 0, idx_safe)
        xs = torch.index_select(x, 0, idx_safe)
        delta = torch.zeros_like(la_sel)
        if self.wa > 0.0:
            l4 = self.aux4(xs)
            delta = delta + self.wa * (l4 - la_sel)
        if self.wb > 0.0:
            l3 = self.aux3(xs)
            delta = delta + self.wb * (l3 - la_sel)
        delta = delta * w_safe
        out = la.clone()
        out.index_add_(0, idx_safe, delta)
        return out


class FixedBlend(nn.Module):
    def __init__(self, big, aux, w):
        super().__init__()
        self.big = big
        self.aux = aux
        self.w = float(w)

    def forward(self, x):
        return (1.0 - self.w) * self.big(x) + self.w * self.aux(x)


def verify(ref_net, path, x_cpu):
    m = torch.jit.load(str(path), map_location='cpu').eval()
    with torch.no_grad():
        a = ref_net(x_cpu[:16].clone())
        b = m(x_cpu[:16].clone())
        d1 = float((a - b).abs().max().item())
        z = torch.rand(3, 3, 32, 32)
        d2 = float((ref_net(z) - m(z)).abs().max().item())
        z1 = x_cpu[:1].clone()
        d3 = float((ref_net(z1) - m(z1)).abs().max().item())
    return max(d1, d2, d3)


def export_selective(out_path, x_cpu, thr, wa, wb):
    big = torch.jit.load(str(WS / 'runs' / 'r9' / 'model.ts'), map_location='cpu').eval()
    aux4 = torch.jit.load(str(WS / 'runs' / 'r4' / 'model.ts'), map_location='cpu').eval() if wa > 0.0 else nn.Identity()
    aux3 = torch.jit.load(str(WS / 'runs' / 'r3' / 'model.ts'), map_location='cpu').eval() if wb > 0.0 else nn.Identity()
    net = SelectiveEnsemble(big, aux4, aux3, thr, wa, wb).eval()
    ex = x_cpu[:8].clone()
    traced = torch.jit.trace(net, ex, check_trace=False)
    mode = 'trace'
    try:
        traced = torch.jit.freeze(traced)
        mode = 'trace+freeze'
    except Exception as e:
        print('[export] freeze failed: %r' % (e,), flush=True)
    traced.save(str(out_path))
    diff = verify(net, out_path, x_cpu)
    return mode, diff


def export_fixed(out_path, x_cpu):
    big = torch.jit.load(str(WS / 'runs' / 'r9' / 'model.ts'), map_location='cpu').eval()
    aux = torch.jit.load(str(WS / 'runs' / 'r3' / 'model.ts'), map_location='cpu').eval()
    net = FixedBlend(big, aux, 0.15).eval()
    ex = x_cpu[:8].clone()
    traced = torch.jit.trace(net, ex, check_trace=False)
    mode = 'trace'
    try:
        traced = torch.jit.freeze(traced)
        mode = 'trace+freeze'
    except Exception as e:
        print('[export] fixed freeze failed: %r' % (e,), flush=True)
    traced.save(str(out_path))
    diff = verify(net, out_path, x_cpu)
    return mode, diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default='/out')
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = get_device()
    print('[r10] device', dev, flush=True)
    t0 = time.time()
    la, l4, l3, y = eval_members(dev)
    base, best, top = search(la, l4, l3, y)
    print('[r10] base_r9_internal_acc=%.4f best=%s' % (base, json.dumps(best)), flush=True)
    x_cpu = load_val(torch.device('cpu'))[0]
    out_path = out_dir / 'model.ts'
    mode = None
    diff = None
    fallback = False
    try:
        mode, diff = export_selective(out_path, x_cpu, best['thr'], best['wa'], best['wb'])
        print('[r10] selective export mode=%s diff=%s' % (mode, diff), flush=True)
        if not (diff == diff and diff < 1e-3):
            raise RuntimeError('selective export verify failed diff=%r' % (diff,))
    except Exception:
        traceback.print_exc()
        fallback = True
        mode, diff = export_fixed(out_path, x_cpu)
        print('[r10] fallback fixed export mode=%s diff=%s' % (mode, diff), flush=True)
    size_mb = out_path.stat().st_size / 1e6
    metrics = {
        'epochs': 1,
        'internal_checks': 1,
        'selected_step': 0,
        'selected_epoch': 0,
        'round': 10,
        'no_new_training': True,
        'baseline_r9_internal_acc': round(base, 5),
        'selected_config': best,
        'selected_internal_acc': best['acc'],
        'grid_top': top,
        'expected_projected_10k_cpu_s': best['projected_10k_s'],
        'export_mode': mode,
        'export_max_diff': diff,
        'fallback_fixed_blend': fallback,
        'size_mb': round(size_mb, 2),
        'cpu_seconds_r10': round(time.time() - t0, 1),
        'candidate': 'confidence-gated selective ensemble of R9 with R4/R3 auxiliaries',
    }
    (out_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    print('[r10] DONE ' + json.dumps(metrics, ensure_ascii=False)[:1800], flush=True)


if __name__ == '__main__':
    main()
