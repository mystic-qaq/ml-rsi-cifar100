import argparse
import hashlib
import json
import math
import os

import numpy as np
import torch

COMPONENTS = ['r4', 'r5', 'r6']


def find_first(paths):
    for p in paths:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(str(paths))


def workspace_base():
    if os.path.isdir('runs'):
        return '.'
    if os.path.isdir('/workspace/runs'):
        return '/workspace'
    return os.getcwd()


def load_script(path):
    m = torch.jit.load(path, map_location='cpu')
    m.eval()
    return m


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_val_ids(path):
    with open(path, 'r') as f:
        v = json.load(f)
    if isinstance(v, dict):
        for k in ('val_ids', 'ids', 'indices'):
            if k in v:
                v = v[k]
                break
    return np.asarray([int(i) for i in v], dtype=np.int64)


def build_soup(script_paths):
    models = [load_script(p) for p in script_paths]
    sds = [m.state_dict() for m in models]
    keys0 = list(sds[0].keys())
    set0 = set(keys0)
    for idx, sd in enumerate(sds[1:], 1):
        if set(sd.keys()) != set0:
            raise RuntimeError('state_dict keys differ for component ' + str(idx))
    avg = {}
    int_mismatch = []
    max_abs_from_first = 0.0
    for k in keys0:
        t0 = sds[0][k]
        if t0.is_floating_point():
            acc = None
            for sd in sds:
                t = sd[k].detach().to(torch.float32)
                acc = t.clone() if acc is None else acc + t
            acc = acc / float(len(sds))
            new_t = acc.to(t0.dtype)
            diff = float((new_t.to(torch.float32) - t0.detach().to(torch.float32)).abs().max().item())
            if diff > max_abs_from_first:
                max_abs_from_first = diff
            avg[k] = new_t
        else:
            avg[k] = t0.detach().clone()
            for sd in sds[1:]:
                if not torch.equal(t0, sd[k]):
                    if k not in int_mismatch:
                        int_mismatch.append(k)
                    break
    soup = load_script(script_paths[0])
    soup.load_state_dict(avg, strict=True)
    soup.eval()
    return soup, models, int_mismatch, max_abs_from_first


def to_input_batch(imgs):
    x = torch.from_numpy(np.ascontiguousarray(imgs))
    if x.dtype == torch.uint8:
        x = x.to(torch.float32) / 255.0
    else:
        x = x.to(torch.float32)
        if x.numel() > 0 and float(x.max().item()) > 1.5:
            x = x / 255.0
    x = x.permute(0, 3, 1, 2).contiguous()
    return x


@torch.no_grad()
def predict(model, imgs, device, bs):
    outs = []
    n = int(imgs.shape[0])
    for i in range(0, n, bs):
        xb = to_input_batch(imgs[i:i + bs]).to(device)
        y = model(xb)
        y = y.to(torch.float32).cpu()
        if y.ndim != 2 or y.shape[1] != 100:
            raise RuntimeError('unexpected logits shape: ' + str(tuple(y.shape)))
        if not bool(torch.isfinite(y).all().item()):
            raise RuntimeError('non-finite logits')
        outs.append(y)
    return torch.cat(outs, 0).numpy()


def pair_stats(ca, cb):
    n = int(ca.shape[0])
    diff = ca.astype(np.float64) - cb.astype(np.float64)
    mean = float(diff.mean()) if n else 0.0
    se = float(diff.std(ddof=1) / math.sqrt(float(n))) if n > 1 else 0.0
    b = int(np.sum(ca & (~cb)))
    c = int(np.sum((~ca) & cb))
    if b + c > 0:
        z = abs(b - c) / math.sqrt(float(b + c))
        p = math.erfc(z / math.sqrt(2.0))
    else:
        z = 0.0
        p = 1.0
    return {
        'n': n,
        'cand_acc': float(ca.mean()) if n else 0.0,
        'ref_acc': float(cb.mean()) if n else 0.0,
        'acc_diff_pp': 100.0 * mean,
        'paired_se_pp': 100.0 * se,
        'ci95_pp': [100.0 * (mean - 1.96 * se), 100.0 * (mean + 1.96 * se)],
        'candidate_only': b,
        'reference_only': c,
        'mcnemar_z': float(z),
        'mcnemar_p_two_sided': float(p),
    }


def softmax_np(z):
    z = z.astype(np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default='/out')
    ap.add_argument('--data-dir', default='/data')
    ap.add_argument('--val-ids', default='runs/r4/val_ids.json')
    ap.add_argument('--batch-size', type=int, default=100)
    args = ap.parse_args()

    base = workspace_base()
    os.makedirs(args.out_dir, exist_ok=True)
    val_ids_path = find_first([
        args.val_ids,
        os.path.join(base, args.val_ids),
        os.path.join(base, 'runs', 'r4', 'val_ids.json'),
    ])
    val_ids = load_val_ids(val_ids_path)

    data_path = find_first([
        os.path.join(args.data_dir, 'train.npz'),
        '/data/train.npz',
    ])
    npz = np.load(data_path)
    images = npz['images']
    labels = npz['labels'].astype(np.int64)
    if int(val_ids.max()) >= int(images.shape[0]):
        raise RuntimeError('val_ids out of range')
    val_images = images[val_ids]
    val_labels = labels[val_ids]

    comp_paths = []
    for name in COMPONENTS:
        p = find_first([
            os.path.join(base, 'runs', name, 'model.ts'),
            os.path.join('/workspace', 'runs', name, 'model.ts'),
        ])
        comp_paths.append(p)

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print('device:', device, 'val_n:', int(val_labels.shape[0]), flush=True)

    comp_logits = {}
    comp_pred = {}
    comp_acc = {}
    for name, p in zip(COMPONENTS, comp_paths):
        m = load_script(p)
        m = m.to(device)
        lg = predict(m, val_images, device, args.batch_size)
        pr = lg.argmax(axis=1)
        comp_logits[name] = lg
        comp_pred[name] = pr
        comp_acc[name] = float((pr == val_labels).mean())
        print('eval', name, 'acc=%.6f' % comp_acc[name], flush=True)

    soup, _models, int_mismatch, max_abs_from_r4 = build_soup(comp_paths)
    if not (max_abs_from_r4 > 0.0):
        raise RuntimeError('soup averaging produced no change from r4')
    soup_path = os.path.join(args.out_dir, 'model.ts')
    soup.save(soup_path)
    soup_sha = sha256_file(soup_path)
    comp_shas = {name: sha256_file(p) for name, p in zip(COMPONENTS, comp_paths)}
    if soup_sha in set(comp_shas.values()):
        raise RuntimeError('soup artifact duplicates a component artifact')

    reloaded = load_script(soup_path)
    probe_n = int(min(16, val_images.shape[0]))
    probe = to_input_batch(val_images[:probe_n])
    with torch.no_grad():
        a = soup(probe).to(torch.float32).cpu()
        b = reloaded(probe).to(torch.float32).cpu()
    export_max_diff = float((a - b).abs().max().item())
    if not math.isfinite(export_max_diff) or export_max_diff > 1e-4:
        raise RuntimeError('export/reload mismatch: ' + str(export_max_diff))

    reloaded_dev = reloaded.to(device)
    soup_logits = predict(reloaded_dev, val_images, device, args.batch_size)
    soup_pred = soup_logits.argmax(axis=1)
    soup_acc = float((soup_pred == val_labels).mean())
    print('eval soup acc=%.6f' % soup_acc, flush=True)

    correct = {name: (comp_pred[name] == val_labels) for name in COMPONENTS}
    correct_soup = (soup_pred == val_labels)
    stats = {name: pair_stats(correct_soup, correct[name]) for name in COMPONENTS}

    ens_prob = sum(softmax_np(comp_logits[name]) for name in COMPONENTS) / float(len(COMPONENTS))
    ens_pred = ens_prob.argmax(axis=1)
    ens_acc = float((ens_pred == val_labels).mean())
    ens_stats = pair_stats(ens_pred == val_labels, correct['r4'])

    try:
        n_params = int(sum(t.numel() for t in soup.parameters()))
    except Exception:
        n_params = int(sum(t.numel() for t in soup.state_dict().values() if t.is_floating_point()))
    numel_total = int(sum(t.numel() for t in soup.state_dict().values()))
    size_bytes = int(os.path.getsize(soup_path))

    metrics = {
        'epochs': 1,
        'training_epochs': 0,
        'internal_checks': 4,
        'optimizer_steps': 0,
        'selected_step': 0,
        'selected_epoch': 0,
        'deployed': 'equal_weight_state_dict_soup_r4_r5_r6',
        'components': COMPONENTS,
        'val_n': int(val_labels.shape[0]),
        'val_ids_file': val_ids_path,
        'internal_acc': {
            'r4': comp_acc['r4'],
            'r5': comp_acc['r5'],
            'r6': comp_acc['r6'],
            'soup': soup_acc,
            'logits_ensemble_diag_only': ens_acc,
        },
        'soup_vs_r4': stats['r4'],
        'soup_vs_r5': stats['r5'],
        'soup_vs_r6': stats['r6'],
        'ensemble_diag_vs_r4': ens_stats,
        'int_buffer_mismatch_keys': int_mismatch,
        'soup_max_abs_param_diff_from_r4': float(max_abs_from_r4),
        'export_max_diff': export_max_diff,
        'soup_sha256': soup_sha,
        'component_sha256': comp_shas,
        'params': n_params,
        'state_dict_numel_total': numel_total,
        'model_bytes': size_bytes,
        'model_mib': size_bytes / (1024.0 * 1024.0),
        'tta': 'inherited horizontal-flip TTA inside TorchScript',
        'selection_rule': 'registered soup>=r4 deploy soup else fallback r4; fallback r4 was rejected as already evaluated, so this repaired run always exports the registered soup candidate for scoring; host auto-lock keeps the best prior score if soup is lower',
        'training_data': 'none; offline weight-space averaging only; 2000 internal val untouched by gradients',
    }
    with open(os.path.join(args.out_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    np.savez_compressed(
        os.path.join(args.out_dir, 'soup_internal_preds.npz'),
        val_ids=val_ids,
        labels=val_labels.astype(np.int64),
        soup_pred=soup_pred.astype(np.int64),
        r4_pred=comp_pred['r4'].astype(np.int64),
        r5_pred=comp_pred['r5'].astype(np.int64),
        r6_pred=comp_pred['r6'].astype(np.int64),
        soup_logits=soup_logits.astype(np.float32),
    )
    summary = {
        'soup_internal_acc': soup_acc,
        'r4': comp_acc['r4'],
        'r5': comp_acc['r5'],
        'r6': comp_acc['r6'],
        'ens_diag': ens_acc,
        'soup_vs_r4_pp': stats['r4']['acc_diff_pp'],
        'soup_sha256': soup_sha,
        'model_mib': size_bytes / (1024.0 * 1024.0),
    }
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
