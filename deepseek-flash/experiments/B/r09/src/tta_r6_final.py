#!/usr/bin/env python3
'''Round 6: horizontal-flip TTA + equal-weight logit ensemble of R4 (w64) and R3 (w36).'''
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class FlipTTAEnsemble(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.a = a
        self.b = b

    def forward(self, x):
        xf = torch.flip(x, [3])
        return 0.25 * (self.a(x) + self.a(xf) + self.b(x) + self.b(xf))


def load_ts(path):
    m = torch.jit.load(str(path), map_location='cpu')
    m.eval()
    return m


def logical_forward(a, b, x):
    xf = torch.flip(x, [3])
    return 0.25 * (a(x) + a(xf) + b(x) + b(xf))


def export_verified(a_path, b_path, out_path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    example = torch.rand(2, 3, 32, 32)
    last_err = None
    for name, do_freeze in (('freeze', True), ('plain', False)):
        tmp = out_path.with_name(out_path.name + '.tmp')
        try:
            a = load_ts(a_path)
            b = load_ts(b_path)
            mod = FlipTTAEnsemble(a, b).eval()
            traced = torch.jit.trace(mod, example, check_trace=False)
            if do_freeze:
                traced = torch.jit.freeze(traced)
            traced.save(str(tmp))
            reloaded = load_ts(tmp)
            with torch.no_grad():
                ref = logical_forward(a, b, example)
                got = reloaded(example)
                diff = float((got - ref).abs().max())
                ok = (tuple(got.shape) == tuple(ref.shape)) and bool(torch.isfinite(got).all()) and diff <= 1e-4
                checks = {}
                for bs in (1, 7):
                    xd = torch.rand(bs, 3, 32, 32)
                    r = logical_forward(a, b, xd)
                    g = reloaded(xd)
                    d = float((g - r).abs().max())
                    checks[str(bs)] = d
                    ok = ok and tuple(g.shape) == (bs, 100) and bool(torch.isfinite(g).all()) and d <= 1e-4
            if ok:
                tmp.replace(out_path)
                return {'mode': name, 'export_max_diff': diff, 'batch_max_diff': checks,
                        'size_mb': round(out_path.stat().st_size / 1e6, 2)}
            last_err = name + ': verify failed diff=' + str(diff) + ' checks=' + str(checks)
        except Exception as e:
            last_err = name + ': ' + repr(e)
            traceback.print_exc()
        try:
            tmp.unlink()
        except OSError:
            pass
    raise RuntimeError(last_err)


def bench_ts(path, n=64, reps=2):
    m = load_ts(path)
    torch.manual_seed(1)
    x = torch.rand(n, 3, 32, 32)
    with torch.no_grad():
        m(x)
        t0 = time.perf_counter()
        for _ in range(reps):
            m(x)
        dt = (time.perf_counter() - t0) / reps
    return {'n': n, 'reps': reps, 'threads': torch.get_num_threads(),
            'batch_s': round(dt, 3), 'est_10k_s': round(dt * 10000.0 / n, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='/out/model.ts')
    ap.add_argument('--a', default='runs/r4/model.ts')
    ap.add_argument('--b', default='runs/r3/model.ts')
    ap.add_argument('--bench', type=int, default=0)
    ap.add_argument('--skip-val', type=int, default=0)
    ap.add_argument('--val-per-class', type=int, default=20)
    ap.add_argument('--split-seed', type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(0)
    out_path = Path(args.out)
    einfo = export_verified(args.a, args.b, out_path)
    print('[export] ' + json.dumps(einfo), flush=True)
    reloaded = load_ts(out_path)

    metrics = {
        'round': 6,
        'kind': 'flip_tta_equal_logit_ensemble',
        'members': [{'path': args.a, 'weight': 0.5}, {'path': args.b, 'weight': 0.5}],
        'tta': 'per-member original+horizontal-flip logit mean, then 0.5/0.5 member average',
        'epochs': 1,
        'internal_checks': 0,
        'selected_step': 0,
        'selected_epoch': 0,
        'export': einfo,
        'export_seconds': round(time.time() - t0, 2),
        'threads': torch.get_num_threads(),
    }

    if args.bench:
        binfo = bench_ts(out_path, n=int(args.bench), reps=2)
        metrics['bench'] = binfo
        print('[bench] ' + json.dumps(binfo), flush=True)

    if not args.skip_val:
        try:
            import pool
            d = np.load('/data/train.npz')
            images = d['images']
            labels = d['labels']
            _, va = pool.indices(labels, args.val_per_class, args.split_seed)
            x = torch.from_numpy(images[va]).permute(0, 3, 1, 2).contiguous().float() / 255.0
            y = torch.from_numpy(labels[va]).long()
            a = load_ts(args.a)
            b = load_ts(args.b)
            la0s = []
            la1s = []
            lb0s = []
            lb1s = []
            with torch.no_grad():
                for j in range(0, len(x), 256):
                    xb = x[j:j + 256]
                    xf = torch.flip(xb, [3])
                    la0s.append(a(xb).float())
                    la1s.append(a(xf).float())
                    lb0s.append(b(xb).float())
                    lb1s.append(b(xf).float())
                la0 = torch.cat(la0s)
                la1 = torch.cat(la1s)
                lb0 = torch.cat(lb0s)
                lb1 = torch.cat(lb1s)
                xs = x[:64]
                ref = 0.25 * (a(xs) + a(torch.flip(xs, [3])) + b(xs) + b(torch.flip(xs, [3])))
                got = reloaded(xs)
                pdiff = float((got - ref).abs().max())

            def acc(l):
                return round(float((l.argmax(1) == y).float().mean()), 5)

            metrics['internal_val'] = {
                'n': int(len(x)),
                'member_a_plain_acc': acc(la0),
                'member_a_flip_tta_acc': acc(0.5 * (la0 + la1)),
                'member_b_plain_acc': acc(lb0),
                'member_b_flip_tta_acc': acc(0.5 * (lb0 + lb1)),
                'ensemble_plain_acc': acc(0.5 * (la0 + lb0)),
                'ensemble_flip_tta_acc': acc(0.25 * (la0 + la1 + lb0 + lb1)),
                'export_vs_logical_max_diff': pdiff,
            }
            print('[val] ' + json.dumps(metrics['internal_val']), flush=True)
        except Exception as e:
            traceback.print_exc()
            metrics['internal_val_error'] = repr(e)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    (out_path.parent / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    print('[metrics] ' + json.dumps(metrics), flush=True)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
