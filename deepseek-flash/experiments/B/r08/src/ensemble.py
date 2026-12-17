import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

SRC_DIR = Path(__file__).resolve().parent


class LogitEnsemble(nn.Module):
    def __init__(self, model_paths):
        super().__init__()
        mods = []
        for p in model_paths:
            m = torch.jit.load(str(p), map_location='cpu')
            m.eval()
            mods.append(m)
        self.models = nn.ModuleList(mods)

    def forward(self, x):
        out = None
        for m in self.models:
            y = m(x)
            out = y if out is None else out + y
        return out / len(self.models)


def resolve_paths(models):
    paths = []
    for p in models:
        cands = [Path(p), SRC_DIR / p, SRC_DIR.parent / p]
        q = next((c for c in cands if c.exists()), None)
        assert q is not None, f'missing model: {p}'
        paths.append(q)
    return paths


def internal_val(paths, ens_path):
    import numpy as np
    sys.path.insert(0, str(SRC_DIR))
    import pool

    with np.load('/data/train.npz', allow_pickle=False) as d:
        images, labels = d['images'], d['labels']
    _, va = pool.indices(labels, 20, 0)
    x = torch.from_numpy(images[va]).permute(0, 3, 1, 2).contiguous().float() / 255.0
    y = torch.from_numpy(labels[va]).long()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    accs = {}
    total = None
    all_paths = [(p.stem, p) for p in paths] + [('ensemble', ens_path)]
    for name, p in all_paths:
        m = torch.jit.load(str(p), map_location='cpu').eval().to(dev)
        logits = []
        with torch.no_grad():
            for i in range(0, len(x), 256):
                logits.append(m(x[i:i + 256].to(dev)).cpu())
        logits = torch.cat(logits)
        accs[name] = round(float((logits.argmax(1) == y).float().mean()), 5)
        if name == 'ensemble':
            total = logits
    return accs, round(float((total.argmax(1) == y).float().mean()), 5), int(len(va)), dev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='/out/model.ts')
    ap.add_argument('--models', nargs='+', default=['src/ens/r4.ts', 'src/ens/r3.ts'])
    ap.add_argument('--val', action='store_true')
    a = ap.parse_args()
    paths = resolve_paths(a.models)
    t0 = time.time()
    wrapper = LogitEnsemble(paths).eval()
    example = torch.rand(4, 3, 32, 32)
    with torch.no_grad():
        ref = wrapper(example)
        traced = torch.jit.trace(wrapper, example)
        traced = torch.jit.freeze(traced.eval())
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    traced.save(str(out))
    reloaded = torch.jit.load(str(out), map_location='cpu').eval()
    with torch.no_grad():
        got = reloaded(example)
    diff = float((got - ref).abs().max())
    finite = bool(torch.isfinite(got).all())
    size_mb = out.stat().st_size / (1024 * 1024)
    print(f'[export] {out} size={size_mb:.1f}MB max_diff={diff:.2e} finite={finite} t={time.time()-t0:.1f}s', flush=True)
    assert diff < 1e-4 and finite, 'export mismatch'
    metrics = {
        'kind': 'logit_ensemble_equal_weights',
        'members': [p.name for p in paths],
        'weights': [1.0 / len(paths)] * len(paths),
        'size_mb': round(size_mb, 2),
        'export_max_diff': diff,
        'export_seconds': round(time.time() - t0, 2),
    }
    if a.val:
        try:
            accs, ens_acc, n_val, dev = internal_val(paths, out)
            metrics.update({'internal_val_n': n_val, 'internal_val_accs': accs,
                            'internal_ensemble_acc': ens_acc, 'val_device': dev})
            print('[val] ' + json.dumps(accs) + f' ens={ens_acc} dev={dev}', flush=True)
        except Exception as e:
            print('[warn] internal val failed: ' + repr(e), flush=True)
            metrics['internal_val_error'] = repr(e)
    (out.parent / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    print('DONE ' + json.dumps(metrics), flush=True)


if __name__ == '__main__':
    main()
