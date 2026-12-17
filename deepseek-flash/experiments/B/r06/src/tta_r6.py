#!/usr/bin/env python3
# Round 6: horizontal-flip TTA equal-logit ensemble of R4 (w64) and R3 (w36).
import argparse
import json
import time
from pathlib import Path

import torch


def find_path(rel):
    p = Path(rel)
    if p.exists():
        return p
    for base in (Path('/workspace'), Path.cwd()):
        q = base / rel
        if q.exists():
            return q
    raise FileNotFoundError(rel)


class FlipTTAEnsemble(torch.nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.a = a
        self.b = b

    def forward(self, x):
        xf = torch.flip(x, dims=[3])
        ya = 0.5 * (self.a(x) + self.a(xf))
        yb = 0.5 * (self.b(x) + self.b(xf))
        return 0.5 * ya + 0.5 * yb


def bench_fn(fn, n=256, bs=128):
    x = torch.rand(n, 3, 32, 32)
    with torch.inference_mode():
        fn(x[:4])
        t0 = time.time()
        for i in range(0, n, bs):
            fn(x[i:i + bs])
        dt = time.time() - t0
    return dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='/out/model.ts')
    ap.add_argument('--a', default='runs/r4/model.ts')
    ap.add_argument('--b', default='runs/r3/model.ts')
    ap.add_argument('--optimize', type=int, default=0)
    ap.add_argument('--bench', type=int, default=0)
    ap.add_argument('--smoke', type=int, default=0)
    args = ap.parse_args()

    t_start = time.time()
    pa = find_path(args.a)
    pb = find_path(args.b)
    print('[load]', pa, pb, 'threads', torch.get_num_threads(), flush=True)
    mod_a = torch.jit.load(str(pa), map_location='cpu').eval()
    mod_b = torch.jit.load(str(pb), map_location='cpu').eval()
    wrapper = FlipTTAEnsemble(mod_a, mod_b).eval()
    example = torch.rand(2, 3, 32, 32)
    with torch.inference_mode():
        ref = wrapper(example)
    print('[eager]', tuple(ref.shape), bool(torch.isfinite(ref).all()), flush=True)

    with torch.no_grad():
        traced = torch.jit.trace(wrapper, example)
    try:
        traced = torch.jit.freeze(traced)
        print('[freeze] ok', flush=True)
    except Exception as e:
        print('[warn] freeze failed:', repr(e), flush=True)
    if args.optimize:
        try:
            traced = torch.jit.optimize_for_inference(traced)
            print('[opt] optimize_for_inference ok', flush=True)
        except Exception as e:
            print('[warn] optimize_for_inference failed:', repr(e), flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + '.tmp')
    traced.save(str(tmp))
    tmp.replace(out)
    size_mb = out.stat().st_size / (1024 * 1024)
    print('[export]', out, 'size_mb', round(size_mb, 1), 't', round(time.time() - t_start, 1), flush=True)

    reloaded = torch.jit.load(str(out), map_location='cpu').eval()
    with torch.inference_mode():
        got = reloaded(example)
    diff = float((got - ref).abs().max())
    finite = bool(torch.isfinite(got).all())
    print('[verify] max_diff', diff, 'finite', finite, flush=True)
    assert finite and diff < 1e-3, 'export mismatch'
    for n in (1, 7):
        with torch.inference_mode():
            y = reloaded(torch.rand(n, 3, 32, 32))
        assert tuple(y.shape) == (n, 100) and bool(torch.isfinite(y).all())
    print('[verify] dynamic batch ok', flush=True)

    if args.bench:
        n = int(args.bench)
        dt_e = bench_fn(wrapper, n=n)
        dt_t = bench_fn(reloaded, n=n)
        print('[bench] n', n, 'eager_s', round(dt_e, 2), 'ts_s', round(dt_t, 2),
              'ts_10k_s', round(dt_t * 10000.0 / n, 1), flush=True)

    if not args.smoke:
        metrics = {
            'round': 6,
            'kind': 'flip_tta_equal_logit_ensemble',
            'members': [
                {'path': str(pa), 'weight': 0.5},
                {'path': str(pb), 'weight': 0.5},
            ],
            'tta': 'per-member original+horizontal-flip logit mean, then 0.5/0.5 member average',
            'epochs': 0,
            'internal_checks': 0,
            'selected_step': 0,
            'selected_epoch': 0,
            'size_mb': round(size_mb, 2),
            'export_max_diff': diff,
            'export_seconds': round(time.time() - t_start, 2),
            'optimize_for_inference': bool(args.optimize),
        }
        (out.parent / 'metrics.json').write_text(json.dumps(metrics, indent=2))
        print('[metrics]', json.dumps(metrics), flush=True)


if __name__ == '__main__':
    main()
