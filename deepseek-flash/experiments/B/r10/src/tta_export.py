import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

SRC_DIR = Path(__file__).resolve().parent
ROOT = SRC_DIR.parent


def resolve(p):
    for c in (Path(p), ROOT / p, SRC_DIR / p, Path('/workspace') / p):
        if c.exists():
            return c
    raise FileNotFoundError(p)


class Member(nn.Module):
    def __init__(self, m, tta):
        super().__init__()
        self.m = m
        self.tta = bool(tta)

    def forward(self, x):
        y = self.m(x)
        if self.tta:
            y = 0.5 * (y + self.m(torch.flip(x, [3])))
        return y


class Ensemble(nn.Module):
    def __init__(self, models, weights, tta):
        super().__init__()
        self.models = nn.ModuleList([Member(m, tta) for m in models])
        self.weights = [float(w) for w in weights]

    def forward(self, x):
        out = self.models[0](x) * self.weights[0]
        for i in range(1, len(self.models)):
            out = out + self.models[i](x) * self.weights[i]
        return out


def load_val_ids(labels, per_class=20, seed=0):
    cands = [ROOT / 'runs/r4/val_ids.json', Path('/workspace/runs/r4/val_ids.json'), ROOT / 'runs/r3/val_ids.json']
    for p in cands:
        if not p.exists():
            continue
        try:
            obj = json.loads(p.read_text())
        except Exception:
            continue
        ids = None
        if isinstance(obj, list):
            ids = obj
        elif isinstance(obj, dict):
            for k in ('val', 'val_ids', 'va', 'indices'):
                if isinstance(obj.get(k), list):
                    ids = obj[k]
                    break
        if ids:
            a = np.asarray(ids, dtype=np.int64)
            if a.min() >= 0 and a.max() < len(labels):
                cnt = np.bincount(labels[a], minlength=100)
                if int(cnt.min()) >= per_class - 2 and int(cnt.max()) <= per_class + 2:
                    return a
    sys.path.insert(0, str(SRC_DIR))
    import pool
    _, va = pool.indices(labels, per_class, seed)
    return np.asarray(va, dtype=np.int64)


def internal_eval(models, names, weights):
    with np.load('/data/train.npz', allow_pickle=False) as d:
        images = d['images']
        labels = d['labels']
    va = load_val_ids(labels)
    x = torch.from_numpy(images[va]).permute(0, 3, 1, 2).contiguous().float() / 255.0
    y = torch.from_numpy(labels[va]).long()
    n = int(len(x))
    plain = {}
    comb = {}
    accs = {}
    with torch.no_grad():
        for name, m in zip(names, models):
            l0 = []
            l1 = []
            for j in range(0, n, 256):
                xb = x[j:j + 256]
                l0.append(m(xb).float())
                l1.append(m(torch.flip(xb, [3])).float())
            l0 = torch.cat(l0)
            l1 = torch.cat(l1)
            plain[name] = l0
            comb[name] = 0.5 * (l0 + l1)
            accs[name] = round(float((l0.argmax(1) == y).float().mean()), 5)
    ep = None
    et = None
    for name, w in zip(names, weights):
        ep = plain[name] * w if ep is None else ep + plain[name] * w
        et = comb[name] * w if et is None else et + comb[name] * w
    return {
        'internal_val_n': n,
        'member_plain_acc': accs,
        'ens_plain_acc': round(float((ep.argmax(1) == y).float().mean()), 5),
        'ens_tta_acc': round(float((et.argmax(1) == y).float().mean()), 5),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default='/out')
    ap.add_argument('--models', nargs='+', required=True)
    ap.add_argument('--weights', nargs='+', type=float, default=None)
    ap.add_argument('--tta', action='store_true')
    ap.add_argument('--val', action='store_true')
    ap.add_argument('--bench', type=int, default=0)
    a = ap.parse_args()
    paths = [resolve(p) for p in a.models]
    names = [p.parent.name + '_' + p.stem for p in paths]
    weights = a.weights or [1.0 / len(paths)] * len(paths)
    assert len(weights) == len(paths)
    t0 = time.time()
    models = []
    for p in paths:
        m = torch.jit.load(str(p), map_location='cpu')
        m.eval()
        models.append(m)
    wrapper = Ensemble(models, weights, a.tta).eval()
    example = torch.rand(4, 3, 32, 32)
    with torch.no_grad():
        ref = wrapper(example)
        traced = torch.jit.trace(wrapper, example)
        traced = torch.jit.freeze(traced.eval())
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / 'model.ts'
    traced.save(str(out))
    reloaded = torch.jit.load(str(out), map_location='cpu').eval()
    with torch.no_grad():
        got = reloaded(example)
    diff = float((got - ref).abs().max())
    finite = bool(torch.isfinite(got).all())
    size_mb = out.stat().st_size / (1024 * 1024)
    print(f'[export] {out} size={size_mb:.1f}MB max_diff={diff:.2e} finite={finite} t={time.time()-t0:.1f}s', flush=True)
    assert diff < 1e-4 and finite
    metrics = {
        'kind': 'logit_ensemble_tta' if a.tta else 'logit_ensemble',
        'members': names,
        'member_paths': [str(p) for p in paths],
        'weights': weights,
        'tta': bool(a.tta),
        'size_mb': round(size_mb, 2),
        'export_max_diff': diff,
        'export_seconds': round(time.time() - t0, 2),
    }
    if a.bench:
        n = int(a.bench)
        xb = torch.rand(n, 3, 32, 32)
        t1 = time.time()
        with torch.no_grad():
            for j in range(0, n, 128):
                reloaded(xb[j:j + 128])
        dt = time.time() - t1
        metrics['bench_n'] = n
        metrics['bench_seconds'] = round(dt, 2)
        metrics['est_10k_cpu_s'] = round(dt * 10000.0 / n, 1)
        print(f'[bench] n={n} t={dt:.1f}s est_10k={dt*10000.0/n:.1f}s', flush=True)
    if a.val:
        try:
            metrics.update(internal_eval(models, names, weights))
        except Exception as e:
            import traceback
            traceback.print_exc()
            metrics['internal_val_error'] = repr(e)
        print('[val] ' + json.dumps(metrics, default=str), flush=True)
    (out_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
