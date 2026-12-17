#!/usr/bin/env python3
# Round 10 deployment candidate: equal-weight logit ensemble of R4/R5/R6 base models with fixed horizontal-flip TTA.
# No training/weight updates. Same 2000-image internal split as R4-R9 for diagnostics only.
# Export rule fixed in advance: export the 3-member flip-TTA ensemble regardless of internal diagnostics.
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import ResNetCIFAR

MEMBERS = ['r4', 'r5', 'r6']


def find_path(*parts):
    here = os.path.dirname(os.path.abspath(__file__))
    cands = [here, os.path.dirname(here), os.getcwd(), '/workspace']
    seen = set()
    for base in cands:
        if base in seen:
            continue
        seen.add(base)
        p = os.path.join(base, *parts)
        if os.path.exists(p):
            return p
    return os.path.join(os.getcwd(), *parts)


class FlipLogitEnsemble(nn.Module):
    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)
        self.n = float(len(members))

    def forward(self, x):
        xf = torch.flip(x, [-1])
        out = None
        for m in self.members:
            y = m(x) + m(xf)
            out = y if out is None else out + y
        return out * (0.5 / self.n)


def load_val_ids(path):
    obj = json.load(open(path))
    if isinstance(obj, dict):
        for k in ('val_ids', 'ids', 'val', 'indices', 'val_idx'):
            if k in obj and isinstance(obj[k], list):
                obj = obj[k]
                break
    return [int(i) for i in obj]


def load_member(name):
    path = find_path('runs', name, 'model.ts')
    ts = torch.jit.load(path, map_location='cpu')
    sd = ts.m.state_dict()
    m = ResNetCIFAR(num_classes=100, width=64, blocks=2, dropout=0.0)
    res = m.load_state_dict(sd, strict=False)
    bad = [k for k in res.missing_keys if 'num_batches_tracked' not in k]
    if bad or res.unexpected_keys:
        raise RuntimeError('%s mismatch missing=%s unexpected=%s' % (name, bad[:5], res.unexpected_keys[:5]))
    m.eval()
    return m


def batch_logits(model, x, device, bs=256):
    model.eval()
    model.to(device)
    outs = []
    with torch.inference_mode():
        for i in range(0, x.shape[0], bs):
            outs.append(model(x[i:i + bs].to(device)).float().cpu())
    return torch.cat(outs, 0)


def acc(logits, y):
    return round(float((logits.argmax(1) == y).float().mean().item()), 4)


def bench(model, x, bs=128, repeats=2):
    model.eval()
    with torch.inference_mode():
        _ = model(x[:8])
        best = 1e9
        for _ in range(repeats):
            t0 = time.time()
            for i in range(0, x.shape[0], bs):
                _ = model(x[i:i + bs])
            best = min(best, time.time() - t0)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', type=str, default='/out')
    ap.add_argument('--data', type=str, default='/data/train.npz')
    ap.add_argument('--val-ids', type=str, default='')
    ap.add_argument('--members', type=str, default=','.join(MEMBERS))
    ap.add_argument('--skip-internal', action='store_true')
    ap.add_argument('--bench', action='store_true')
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.set_num_threads(min(4, os.cpu_count() or 4))
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    names = [s.strip() for s in args.members.split(',') if s.strip()]
    members = [load_member(n) for n in names]
    nparams = int(sum(p.numel() for p in members[0].parameters()))
    print('members', names, 'params_each', nparams, 'device', device, 'cuda_avail', torch.cuda.is_available(), flush=True)

    internal = {}
    checks = 0
    if not args.skip_internal:
        try:
            vp = args.val_ids if args.val_ids and os.path.exists(args.val_ids) else find_path('runs', 'r4', 'val_ids.json')
            if not os.path.exists(vp):
                vp = find_path('src', 'r4_val_ids.json')
            ids = load_val_ids(vp)
            d = np.load(args.data)
            imgs_np = np.asarray(d['images'][ids])
            labels_np = np.asarray(d['labels'][ids])
            imgs = torch.from_numpy(imgs_np).permute(0, 3, 1, 2).contiguous().float() / 255.0
            y = torch.from_numpy(labels_np).long()
            print('internal_n', len(ids), 'shape', tuple(imgs.shape), 'val_ids_path', vp, flush=True)
            per_base = {}
            per_tta = {}
            for n, m in zip(names, members):
                b = batch_logits(m, imgs, device)
                f = batch_logits(m, torch.flip(imgs, [-1]), device)
                per_base[n] = b
                per_tta[n] = 0.5 * (b + f)
                internal[n + '_base'] = acc(b, y)
                internal[n + '_tta'] = acc(per_tta[n], y)
                checks += 2
                print('single', n, 'base', internal[n + '_base'], 'tta', internal[n + '_tta'], flush=True)
            ens_b = sum(per_base[n] for n in names) / float(len(names))
            ens_t = sum(per_tta[n] for n in names) / float(len(names))
            internal['ens%d_base' % len(names)] = acc(ens_b, y)
            internal['ens%d_tta' % len(names)] = acc(ens_t, y)
            checks += 2
            print('ensemble base', internal['ens%d_base' % len(names)], 'tta', internal['ens%d_tta' % len(names)], flush=True)
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    pair = 0.5 * (per_base[names[i]] + per_base[names[j]])
                    key = 'ens2_%s_%s_base' % (names[i], names[j])
                    internal[key] = acc(pair, y)
                    checks += 1
            print('internal_all', json.dumps(internal), flush=True)
        except Exception as e:
            internal['error'] = repr(e)[:500]
            print('internal_eval_error', repr(e), flush=True)
        finally:
            for m in members:
                m.cpu()

    ens = FlipLogitEnsemble(members).eval()
    example = torch.rand(4, 3, 32, 32)
    scripted = torch.jit.trace(ens, example, check_trace=False)
    xd = torch.rand(4, 3, 32, 32)
    with torch.inference_mode():
        ref = ens(xd)
        got = scripted(xd)
    diff = float((ref - got).abs().max())
    dyn = {}
    for bs in (1, 2, 3, 8, 17):
        xb = torch.rand(bs, 3, 32, 32)
        with torch.inference_mode():
            a = ens(xb)
            b = scripted(xb)
        dyn[str(bs)] = float((a - b).abs().max())
    finite = bool(torch.isfinite(got).all())
    print('trace diff', diff, 'dyn_batch_maxdiff', dyn, 'finite', finite, flush=True)
    if max(dyn.values()) > 1e-3 or diff > 1e-3 or not finite:
        raise RuntimeError('trace equivalence check failed')

    out_path = os.path.join(args.out_dir, 'model.ts')
    scripted.save(out_path)
    size_b = os.path.getsize(out_path)
    print('saved', out_path, 'bytes', size_b, 'MiB', round(size_b / 2 ** 20, 2), flush=True)

    bench_info = {}
    if args.bench:
        xb = torch.rand(256, 3, 32, 32)
        te = bench(scripted, xb, bs=128, repeats=2)
        bench_info = {'n': 256, 'seconds': round(te, 3), 'est_10k_s': round(te * 10000.0 / 256.0, 1), 'threads': torch.get_num_threads()}
        print('bench', json.dumps(bench_info), flush=True)

    metrics = {
        'epochs': 1,
        'training_epochs': 0,
        'optimizer_steps': 0,
        'internal_checks': checks,
        'selected_step': 0,
        'selected_epoch': 0,
        'candidate': 'equal-weight logit ensemble r4+r5+r6 with fixed horizontal-flip TTA per member (6 base forwards/image)',
        'members': names,
        'params_per_member': nparams,
        'total_params': nparams * len(names),
        'model_bytes': size_b,
        'model_mib': round(size_b / 2 ** 20, 2),
        'export_mode': 'trace_flip_tta_ensemble',
        'internal_val': internal,
        'deployed_rule': 'fixed in advance: export flip-TTA r4+r5+r6 logit ensemble regardless of internal diagnostics',
        'script_equiv_maxdiff': diff,
        'dynamic_batch_maxdiff': dyn,
        'bench': bench_info,
        'elapsed_s': round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    print('done elapsed_s', metrics['elapsed_s'], flush=True)


if __name__ == '__main__':
    main()
