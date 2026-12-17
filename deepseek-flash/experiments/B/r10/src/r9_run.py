import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class AddThirdFlipTTA(nn.Module):
    # final = (2/3)*AB_flipTTA + (1/3)*0.5*(C(x)+C(flip(x)))
    # AB_flipTTA (runs/r7/model.ts) = 0.25*(A(x)+A(flip)+B(x)+B(flip))
    # overall = equal 1/3 model-level logit average of A=w64, B=w48, C=w36, each with flip TTA
    def __init__(self, ab, c):
        super().__init__()
        self.ab = ab
        self.c = c

    def forward(self, x):
        xf = torch.flip(x, dims=[3])
        ab_out = self.ab(x)
        c_out = 0.5 * (self.c(x) + self.c(xf))
        return (2.0 / 3.0) * ab_out + (1.0 / 3.0) * c_out


def to_images_batch(images_u8):
    x = torch.from_numpy(np.ascontiguousarray(images_u8))
    return x.permute(0, 3, 1, 2).contiguous().float().div_(255.0)


@torch.no_grad()
def run_internal_val(ab_path, c_path, out_path, val_ids, data_dir, batch_size=250):
    with np.load(str(data_dir / 'train.npz'), allow_pickle=False) as dd:
        images = dd['images'][val_ids]
        labels = dd['labels'][val_ids]
    dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    ts = torch.jit.load(str(out_path), map_location=dev).eval()
    ab = torch.jit.load(str(ab_path), map_location=dev).eval()
    c = torch.jit.load(str(c_path), map_location=dev).eval()
    n = int(len(labels))
    ce = ca = cc = 0
    max_ts_diff = 0.0
    for i in range(0, n, batch_size):
        xb = to_images_batch(images[i:i + batch_size]).to(dev)
        yb = torch.from_numpy(np.asarray(labels[i:i + batch_size])).long().to(dev)
        xf = torch.flip(xb, dims=[3])
        z_ab = ab(xb)
        z_c = 0.5 * (c(xb) + c(xf))
        z = (2.0 / 3.0) * z_ab + (1.0 / 3.0) * z_c
        z_ts = ts(xb)
        max_ts_diff = max(max_ts_diff, float((z - z_ts).abs().max()))
        ce += int((z_ts.argmax(1) == yb).sum().item())
        ca += int((z_ab.argmax(1) == yb).sum().item())
        cc += int((z_c.argmax(1) == yb).sum().item())
    return {
        'n': n,
        'device': str(dev),
        'acc_3way_equal_flip_tta': ce / n,
        'acc_ab_w64_w48_flip_tta': ca / n,
        'acc_c_w36_flip_tta': cc / n,
        'ts_vs_py_max_diff': max_ts_diff,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='/out')
    ap.add_argument('--ws', default=None)
    ap.add_argument('--skip-val', action='store_true')
    args = ap.parse_args()
    t0 = time.time()
    ws = Path(args.ws) if args.ws else Path(__file__).resolve().parent.parent
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ab_path = ws / 'runs' / 'r7' / 'model.ts'
    c_path = ws / 'runs' / 'r3' / 'model.ts'
    if not ab_path.exists() or not c_path.exists():
        raise FileNotFoundError('missing inputs: %s %s' % (ab_path, c_path))
    ab = torch.jit.load(str(ab_path), map_location='cpu').eval()
    c = torch.jit.load(str(c_path), map_location='cpu').eval()
    net = AddThirdFlipTTA(ab, c).eval()
    ex = torch.rand(2, 3, 32, 32)
    with torch.no_grad():
        ref = net(ex)
    if tuple(ref.shape) != (2, 100) or not bool(torch.isfinite(ref).all()):
        raise RuntimeError('bad forward output')
    with torch.no_grad():
        traced = torch.jit.trace(net, ex)
    traced = traced.eval()
    mode = 'trace'
    try:
        traced = torch.jit.freeze(traced)
        mode = 'trace+freeze'
    except Exception as e:
        print('[r9] freeze failed: %r' % (e,), flush=True)
    out_path = out_dir / 'model.ts'
    traced.save(str(out_path))
    ts = torch.jit.load(str(out_path), map_location='cpu').eval()
    max_diff = 0.0
    for bs in (2, 7):
        xx = torch.rand(bs, 3, 32, 32)
        with torch.no_grad():
            z = ts(xx)
            r = net(xx)
        diff = float((z - r).abs().max())
        max_diff = max(max_diff, diff)
        if tuple(z.shape) != (bs, 100) or not bool(torch.isfinite(z).all()):
            raise RuntimeError('bad exported output bs=%d' % bs)
        if diff > 1e-3:
            raise RuntimeError('export mismatch %g' % diff)
    size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    print('[r9] export mode=%s size=%.1fMB max_diff=%.2e t=%.1fs' % (mode, size_mb, max_diff, time.time() - t0), flush=True)
    metrics = {
        'round': 9,
        'kind': 'three_model_equal_logit_flip_tta_ensemble',
        'formula': 'final=(2/3)*R7_AB(x)+(1/3)*0.5*(R3(x)+R3(flip(x))) equal 1/3 model-level flip-TTA logit average of w64+w48+w36',
        'members': {
            'A': 'R4 SE-ResNet w64 11.4M seed0 split0 350ep outer0.8058',
            'B': 'R7 second member SE-ResNet w48 ~6.5M seed1 split0 350ep',
            'C': 'R3 SE-ResNet w36 3.62M seed0 split0 500ep outer0.7728',
        },
        'model_weights': {'A': 1.0/3.0, 'B': 1.0/3.0, 'C': 1.0/3.0},
        'source_modules': {'ab': str(ab_path), 'c': str(c_path)},
        'export_mode': mode,
        'size_mb': round(size_mb, 2),
        'export_max_diff': max_diff,
        'export_seconds': round(time.time() - t0, 2),
    }
    val_ids_path = ws / 'runs' / 'r4' / 'val_ids.json'
    if (not args.skip_val) and val_ids_path.exists():
        try:
            val_ids = json.loads(val_ids_path.read_text())
            data_dir = Path('/data')
            if not (data_dir / 'train.npz').exists():
                data_dir = ws / 'data'
            iv = run_internal_val(ab_path, c_path, out_path, val_ids, data_dir)
            metrics['internal_val'] = iv
            print('[r9] internal_val ' + json.dumps(iv), flush=True)
        except Exception as e:
            print('[r9] internal val failed: %r' % (e,), flush=True)
            metrics['internal_val_error'] = repr(e)
    (out_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    print('[r9] DONE ' + json.dumps(metrics, ensure_ascii=False)[:1600], flush=True)


if __name__ == '__main__':
    main()
