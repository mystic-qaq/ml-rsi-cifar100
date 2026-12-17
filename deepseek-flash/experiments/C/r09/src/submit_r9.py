#!/usr/bin/env python3
# Round 9 candidate: equal-weight logit ensemble of R4/R5/R6 with base forward (no flip TTA).
# No training. Internal 2000-image split is diagnostics only; exported candidate is fixed in advance.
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
    for base in (os.getcwd(), '/workspace'):
        p = os.path.join(base, *parts)
        if os.path.exists(p):
            return p
    return os.path.join(os.getcwd(), *parts)


class LogitEnsemble(nn.Module):
    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)
        self.scale = 1.0 / float(len(members))

    def forward(self, x):
        out = self.members[0](x)
        for i in range(1, len(self.members)):
            out = out + self.members[i](x)
        return out * self.scale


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
    m = ResNetCIFAR(num_classes=100, width=64, blocks=2)
    res = m.load_state_dict(sd, strict=False)
    bad = [k for k in res.missing_keys if 'num_batches_tracked' not in k]
    if bad or res.unexpected_keys:
        raise RuntimeError('%s mismatch missing=%s unexpected=%s' % (name, bad[:5], res.unexpected_keys[:5]))
    m.eval()
    return m


def eval_logits(model, x, device, bs=256):
    outs = []
    model.eval()
    with torch.inference_mode():
        for i in range(0, x.shape[0], bs):
            outs.append(model(x[i:i + bs].to(device)).float().cpu())
    return torch.cat(outs, 0)


def acc(logits, y):
    return round(float((logits.argmax(1) == y).float().mean().item()), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', type=str, default='/out')
    ap.add_argument('--data', type=str, default='/data/train.npz')
    ap.add_argument('--val-ids', type=str, default='')
    ap.add_argument('--members', type=str, default=','.join(MEMBERS))
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    names = [s.strip() for s in args.members.split(',') if s.strip()]
    members = [load_member(n) for n in names]
    nparams = sum(p.numel() for p in members[0].parameters())
    print('members', names, 'params_each', nparams, 'device', device, 'cuda_avail', torch.cuda.is_available(), flush=True)

    internal = {}
    checks = 0
    try:
        vp = args.val_ids if args.val_ids and os.path.exists(args.val_ids) else find_path('runs', 'r4', 'val_ids.json')
        ids = load_val_ids(vp)
        d = np.load(args.data)
        imgs = torch.from_numpy(np.array(d['images'][ids])).permute(0, 3, 1, 2).contiguous().float() / 255.0
        y = torch.from_numpy(np.array(d['labels'][ids])).long()
        print('internal_n', len(ids), 'image_shape', tuple(imgs.shape), 'val_ids_path', vp, flush=True)
        per_base = {}
        per_tta = {}
        for n, m in zip(names, members):
            b = eval_logits(m, imgs, device)
            f = eval_logits(m, torch.flip(imgs, [-1]), device)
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
        print('internal_eval_error', repr(e), flush=True)

    ens = LogitEnsemble(members).eval()
    try:
        scripted = torch.jit.script(ens)
        export_mode = 'script'
    except Exception as e:
        print('script_failed', repr(e), 'fallback trace', flush=True)
        scripted = torch.jit.trace(ens, torch.rand(2, 3, 32, 32))
        export_mode = 'trace'
    scripted.eval()

    xs = torch.rand(4, 3, 32, 32)
    with torch.inference_mode():
        ref = ens(xs)
        got = scripted(xs)
        diff = float((ref - got).abs().max())
        orig = 0.0
        for n in names:
            t = torch.jit.load(find_path('runs', n, 'model.ts'), map_location='cpu')
            orig = orig + t.m(xs)
        orig = orig / float(len(names))
        diff2 = float((ref - orig).abs().max())
    print('script_equiv_maxdiff', diff, 'orig_member_maxdiff', diff2, 'export_mode', export_mode, flush=True)

    out_path = os.path.join(args.out_dir, 'model.ts')
    scripted.save(out_path)
    size_b = os.path.getsize(out_path)
    print('saved', out_path, 'bytes', size_b, 'MiB', round(size_b / 2 ** 20, 2), flush=True)

    metrics = {
        'epochs': 1,
        'optimizer_steps': 0,
        'internal_checks': checks,
        'selected_step': 0,
        'selected_epoch': 0,
        'candidate': 'equal-weight logit ensemble r4+r5+r6, base forward (no flip TTA), 3 forwards per image',
        'members': names,
        'params_per_member': nparams,
        'model_bytes': size_b,
        'model_mib': round(size_b / 2 ** 20, 2),
        'export_mode': export_mode,
        'internal_val': internal,
        'deployed_rule': 'fixed in advance: export ens3 base regardless of internal diagnostics',
        'script_equiv_maxdiff': diff,
        'orig_member_maxdiff': diff2,
        'elapsed_s': round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    print('done elapsed_s', metrics['elapsed_s'], flush=True)


if __name__ == '__main__':
    main()
