import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

WS = Path('/workspace')
DATA = Path('/data')
OUT = Path('/out')


class FlipTTAEnsemble(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.a = a
        self.b = b

    def forward(self, x):
        xf = torch.flip(x, dims=[3])
        return 0.25 * (self.a(x) + self.a(xf) + self.b(x) + self.b(xf))


def export_ensemble(a_path, b_path, out_path):
    a = torch.jit.load(str(a_path), map_location='cpu').eval()
    b = torch.jit.load(str(b_path), map_location='cpu').eval()
    net = FlipTTAEnsemble(a, b).eval()
    ex = torch.rand(2, 3, 32, 32)
    with torch.no_grad():
        ref = net(ex)
    mode = 'trace'
    with torch.no_grad():
        traced = torch.jit.trace(net, ex)
    traced = traced.eval()
    try:
        traced = torch.jit.freeze(traced)
        mode = 'trace+freeze'
    except Exception as e:
        print('[r8] freeze failed: %r' % (e,), flush=True)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    traced.save(str(out_path))
    ts = torch.jit.load(str(out_path), map_location='cpu').eval()
    with torch.no_grad():
        z = ts(ex)
        dz = float((z - ref).abs().max())
    size_mb = out_path.stat().st_size / 1e6
    print('[r8] exported mode=%s %.1fMB roundtrip_maxdiff=%.3g shape=%s finite=%s' % (mode, size_mb, dz, tuple(z.shape), bool(torch.isfinite(z).all())), flush=True)
    if dz > 1e-3 or not bool(torch.isfinite(z).all()):
        raise RuntimeError('export validation failed: dz=%g' % dz)
    return {'mode': mode, 'size_mb': round(size_mb, 1), 'export_max_diff': dz}


def compute_internal_val(p4, pb, work):
    try:
        cands = [work / 'val_ids.json', WS / 'runs' / 'r4' / 'val_ids.json']
        val_path = next((p for p in cands if p.exists()), None)
        if val_path is None:
            return {'skipped': 'val_ids.json not found'}
        val_ids = json.loads(val_path.read_text())
        with np.load(DATA / 'train.npz', allow_pickle=False) as dd:
            images = dd['images'][val_ids]
            labels = dd['labels'][val_ids]
        dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        a = torch.jit.load(str(p4), map_location=dev).eval()
        b = torch.jit.load(str(pb), map_location=dev).eval()
        x = torch.from_numpy(np.ascontiguousarray(images)).permute(0, 3, 1, 2).contiguous().float().div_(255.0)
        y = torch.from_numpy(np.asarray(labels)).long()
        n = int(y.numel())
        la0, la1, lb0, lb1 = [], [], [], []
        with torch.no_grad():
            for i in range(0, n, 250):
                xb = x[i:i + 250].to(dev)
                xf = torch.flip(xb, dims=[3])
                la0.append(a(xb).float().cpu())
                la1.append(a(xf).float().cpu())
                lb0.append(b(xb).float().cpu())
                lb1.append(b(xf).float().cpu())
        la0, la1, lb0, lb1 = [torch.cat(t) for t in (la0, la1, lb0, lb1)]
        def acc(lg):
            return round(float((lg.argmax(1) == y).float().mean()), 5)
        return {
            'n': n,
            'val_ids_source': str(val_path),
            'note': 'split-seed1 holdout: clean for member B, member A saw these images during training; internal numbers are optimistic and not used for selection',
            'member_a_plain_acc': acc(la0),
            'member_a_flip_tta_acc': acc(0.5 * (la0 + la1)),
            'member_b_plain_acc': acc(lb0),
            'member_b_flip_tta_acc': acc(0.5 * (lb0 + lb1)),
            'ensemble_plain_acc': acc(0.5 * (la0 + lb0)),
            'ensemble_flip_tta_acc': acc(0.25 * (la0 + la1 + lb0 + lb1)),
        }
    except Exception as e:
        traceback.print_exc()
        return {'error': repr(e)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    work = OUT / '_r8_work'
    if work.exists():
        shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['TMPDIR'] = str(work)
    cmd = [
        sys.executable, '-u', str(WS / 'src' / 'train.py'),
        '--data', str(DATA / 'train.npz'),
        '--out-dir', str(work),
        '--epochs', '350',
        '--batch-size', '256',
        '--lr', '0.2', '--momentum', '0.9', '--weight-decay', '5e-4',
        '--label-smoothing', '0.1', '--warmup-epochs', '5',
        '--width', '56',
        '--blocks', '2', '2', '2', '2',
        '--dropout', '0.15',
        '--pad', '4', '--cutout', '8', '--hflip', '0.5',
        '--mixup-alpha', '0.2', '--cutmix-alpha', '1.0', '--mix-prob', '0.9',
        '--seed', '2',
        '--split-seed', '1',
        '--val-per-class', '20',
        '--eval-every', '500',
        '--select', 'loss',
        '--amp',
    ]
    print('[r8] train cmd: ' + ' '.join(cmd), flush=True)
    t0 = time.time()
    subprocess.run(cmd, cwd=str(WS), env=env, check=True)
    train_sec = time.time() - t0
    print('[r8] train done %.1fs' % train_sec, flush=True)

    p4 = WS / 'runs' / 'r4' / 'model.ts'
    if not p4.exists():
        p4 = WS / 'runs' / 'ens' / 'r4.ts'
    pb = work / 'model.ts'
    if not pb.exists():
        cands = sorted(work.glob('*.ts'))
        if cands:
            pb = cands[0]
    if not pb.exists():
        raise RuntimeError('trained model.ts not found in ' + str(work))
    export_info = export_ensemble(p4, pb, OUT / 'model.ts')

    iv = compute_internal_val(p4, pb, work)

    tm = {}
    try:
        tm = json.loads((work / 'metrics.json').read_text())
    except Exception as e:
        print('[r8] train metrics read failed: %r' % (e,), flush=True)

    metrics = dict(tm)
    metrics.update({
        'round': 8,
        'train_seconds': round(time.time() - t0, 1),
        'width': 56,
        'seed': 2,
        'split_seed': 1,
        'internal_val': iv,
        'export_kind': 'flip_tta_equal_logit_ensemble_r4_w56',
        'export_formula': '0.25*(A(x)+A(flip(x))+B(x)+B(flip(x)))',
        'export': export_info,
    })
    (OUT / 'metrics.json').write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    print('[r8] DONE ' + json.dumps(metrics, ensure_ascii=False)[:2000], flush=True)
    shutil.rmtree(work, ignore_errors=True)


if __name__ == '__main__':
    main()
