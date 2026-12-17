# CIFAR-100: SE-ResNet + mixup/cutmix + cosine schedule + TorchScript export
import argparse, json, math, random, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from model import ResNetSE, export_torchscript, CIFAR100_MEAN, CIFAR100_STD
from pool import load_pool


def parse_args():
    p = argparse.ArgumentParser()
    specs = [('data', '/data/train.npz', str), ('out-dir', '/out', str), ('epochs', 250, int), ('batch-size', 256, int), ('lr', 0.2, float), ('momentum', 0.9, float), ('weight-decay', 5e-4, float), ('label-smoothing', 0.1, float), ('warmup-epochs', 5.0, float), ('min-lr-factor', 0.0, float), ('width', 36, int), ('dropout', 0.15, float), ('pad', 4, int), ('cutout', 8.0, float), ('hflip', 0.5, float), ('mixup-alpha', 0.2, float), ('cutmix-alpha', 1.0, float), ('mix-prob', 0.9, float), ('mix-switch-prob', 0.5, float), ('val-per-class', 20, int), ('split-seed', 0, int), ('seed', 0, int), ('eval-every', 500, int)]
    for k, v, t in specs:
        p.add_argument('--' + k, type=t, default=v)
    p.add_argument('--blocks', type=int, nargs='+', default=[2, 2, 2, 2])
    p.add_argument('--select', default='loss', choices=['loss', 'acc'])
    p.add_argument('--amp', action='store_true')
    return p.parse_args()


def lr_factor(step, wu, tot, mn):
    if wu > 0 and step < wu:
        return (step + 1.0) / float(wu)
    if tot <= wu:
        return float(mn)
    prog = min(max((step - wu) / float(tot - wu), 0.0), 1.0)
    return float(mn) + (1.0 - float(mn)) * 0.5 * (1.0 + math.cos(math.pi * prog))


class Aug:
    def __init__(s, a, dev, seed):
        s.pad, s.cut, s.hf = a.pad, a.cutout, a.hflip
        s.dev = dev
        s.g = torch.Generator(device=dev)
        s.g.manual_seed(int(seed) + 1234)
        s.ar = torch.arange(32, device=dev)
        s.mean = torch.tensor(CIFAR100_MEAN, device=dev).view(1, 3, 1, 1)
        s.std = torch.tensor(CIFAR100_STD, device=dev).view(1, 3, 1, 1)

    def __call__(s, x):
        x = x.float().div_(255.0)
        B = x.size(0)
        d = s.dev
        if s.pad > 0:
            xp = F.pad(x, (s.pad,) * 4, mode='reflect')
            H, W = xp.size(2), xp.size(3)
            ty = torch.randint(0, H - 31, (B,), device=d, generator=s.g)
            tx = torch.randint(0, W - 31, (B,), device=d, generator=s.g)
            bi = torch.arange(B, device=d).view(B, 1, 1, 1)
            ci = torch.arange(3, device=d).view(1, 3, 1, 1)
            ys = (ty[:, None] + s.ar[None]).view(B, 1, 32, 1)
            xs = (tx[:, None] + s.ar[None]).view(B, 1, 1, 32)
            x = xp[bi, ci, ys, xs]
        if s.hf > 0:
            m = torch.rand(B, device=d, generator=s.g) < s.hf
            x = torch.where(m[:, None, None, None], x.flip(-1), x)
        if s.cut > 0:
            h = s.cut / 2.0
            cy = torch.randint(0, 32, (B,), device=d, generator=s.g)
            cx = torch.randint(0, 32, (B,), device=d, generator=s.g)
            pm = ((s.ar[None, :, None] - cy[:, None, None]).abs() < h) & ((s.ar[None, None, :] - cx[:, None, None]).abs() < h)
            x = x.masked_fill(pm[:, None], 0.0)
        return (x - s.mean) / s.std


def onehot_ls(y, n_cls, ls):
    t = torch.full((int(y.size(0)), n_cls), ls / float(n_cls), device=y.device, dtype=torch.float32)
    t.scatter_(1, y.view(-1, 1), 1.0 - ls + ls / float(n_cls))
    return t


def soft_ce(logits, target):
    lp = F.log_softmax(logits.float(), dim=1)
    return -(target * lp).sum(dim=1).mean()


class Mix:
    def __init__(s, a, dev):
        s.mp, s.sp = a.mix_prob, a.mix_switch_prob
        s.a1, s.a2 = a.mixup_alpha, a.cutmix_alpha
        s.dev = dev
        s.g = torch.Generator(device=dev)
        s.g.manual_seed(int(a.seed) + 777)
        s.np = np.random.default_rng(int(a.seed) + 777)

    def __call__(s, x):
        B, C, H, W = x.shape
        d = s.dev
        if s.mp <= 0 or float(torch.rand(1, device=d, generator=s.g)) >= s.mp:
            return x, None, 0.0
        perm = torch.randperm(B, device=d, generator=s.g)
        if float(torch.rand(1, device=d, generator=s.g)) < s.sp:
            lam = float(s.np.beta(s.a2, s.a2))
            cw = max(int(round(W * math.sqrt(max(1.0 - lam, 0.0)))), 1)
            ch = max(int(round(H * math.sqrt(max(1.0 - lam, 0.0)))), 1)
            cx = int(torch.randint(0, W, (1,), device=d, generator=s.g).item())
            cy = int(torch.randint(0, H, (1,), device=d, generator=s.g).item())
            x1 = max(cx - cw // 2, 0)
            x2 = min(cx + cw // 2, W)
            y1 = max(cy - ch // 2, 0)
            y2 = min(cy + ch // 2, H)
            if x2 > x1 and y2 > y1:
                x[:, :, y1:y2, x1:x2] = x[perm][:, :, y1:y2, x1:x2]
                lam = 1.0 - float((x2 - x1) * (y2 - y1)) / float(H * W)
            else:
                lam = 1.0
            return x, perm, lam
        lam = float(s.np.beta(s.a1, s.a1))
        return lam * x + (1.0 - lam) * x[perm], perm, lam


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, xv, yv, dev, amp, bs=512):
    model.eval()
    mean = torch.tensor(CIFAR100_MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR100_STD, device=dev).view(1, 3, 1, 1)
    tot_loss = 0.0
    correct = 0
    n = 0
    for i in range(0, xv.size(0), bs):
        xb = xv[i:i + bs].float().div_(255.0)
        xb = (xb - mean) / std
        yb = yv[i:i + bs]
        if amp and dev.type == 'cuda':
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(xb)
        else:
            logits = model(xb)
        logits = logits.float()
        tot_loss += float(F.cross_entropy(logits, yb, reduction='sum'))
        correct += int((logits.argmax(1) == yb).sum())
        n += int(yb.numel())
    model.train()
    return tot_loss / max(n, 1), correct / max(n, 1)


def main():
    a = parse_args()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_all(a.seed)
    dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    xtr, ytr, xva, yva = load_pool(Path(a.data).parent, str(out_dir), a.val_per_class, a.split_seed)
    xtr = xtr.to(dev)
    ytr = ytr.to(dev)
    xva = xva.to(dev)
    yva = yva.to(dev)
    n_tr = int(xtr.size(0))
    n_va = int(xva.size(0))
    steps_per_epoch = max(1, (n_tr + a.batch_size - 1) // a.batch_size)
    total_steps = int(a.epochs) * steps_per_epoch
    warm = int(round(a.warmup_epochs * steps_per_epoch))

    model = ResNetSE(width=a.width, num_classes=100, blocks=a.blocks, dropout=a.dropout, use_se=True).to(dev)
    n_params = int(sum(p.numel() for p in model.parameters()))
    opt = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=a.momentum, weight_decay=a.weight_decay, nesterov=True)

    aug = Aug(a, dev, a.seed)
    mix = Mix(a, dev)
    g_shuf = torch.Generator(device=dev)
    g_shuf.manual_seed(int(a.seed) + 99)

    t0 = time.time()
    trf = open(out_dir / 'train_log.csv', 'w')
    trf.write('step,epoch,lr,loss,seconds\n')
    evf = open(out_dir / 'eval_log.csv', 'w')
    evf.write('step,epoch,val_loss,val_acc,seconds\n')

    best_loss = float('inf')
    best_acc = -1.0
    best_state = None
    best_step = 0
    best_epoch = 0
    best_time = 0.0
    checks = 0
    step = 0
    run_loss = 0.0
    run_n = 0
    for ep in range(int(a.epochs)):
        perm = torch.randperm(n_tr, device=dev, generator=g_shuf)
        for bi in range(steps_per_epoch):
            idx = perm[bi * a.batch_size:(bi + 1) * a.batch_size]
            if idx.numel() < 2:
                continue
            xb = xtr[idx]
            yb = ytr[idx]
            lr = a.lr * lr_factor(step, warm, total_steps, a.min_lr_factor)
            for pg in opt.param_groups:
                pg['lr'] = lr
            opt.zero_grad(set_to_none=True)
            xin = aug(xb)
            xin, mperm, lam = mix(xin)
            if a.amp and dev.type == 'cuda':
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits = model(xin)
            else:
                logits = model(xin)
            t1 = onehot_ls(yb, 100, a.label_smoothing)
            if mperm is None:
                loss = soft_ce(logits, t1)
            else:
                t2 = t1[mperm]
                loss = lam * soft_ce(logits, t1) + (1.0 - lam) * soft_ce(logits, t2)
            loss.backward()
            opt.step()
            step += 1
            run_loss += float(loss.detach())
            run_n += 1
            if (step % 100 == 0) or (step == total_steps):
                trf.write('%d,%d,%.6f,%.5f,%.1f\n' % (step, ep + 1, lr, run_loss / max(run_n, 1), time.time() - t0))
                trf.flush()
                print('ep %d step %d/%d lr %.4f loss %.4f t %.1fs' % (ep + 1, step, total_steps, lr, run_loss / max(run_n, 1), time.time() - t0), flush=True)
                run_loss = 0.0
                run_n = 0
            if (step % a.eval_every == 0) or (step == total_steps):
                vl, va = evaluate(model, xva, yva, dev, a.amp)
                checks += 1
                evf.write('%d,%d,%.5f,%.5f,%.1f\n' % (step, ep + 1, vl, va, time.time() - t0))
                evf.flush()
                print('[eval] step %d epoch %d val_loss %.4f val_acc %.4f' % (step, ep + 1, vl, va), flush=True)
                better = (vl < best_loss) if a.select == 'loss' else (va > best_acc)
                if better:
                    best_loss = vl
                    best_acc = va
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    best_step = step
                    best_epoch = ep + 1
                    best_time = time.time() - t0
    trf.close()
    evf.close()

    if best_state is not None:
        model.load_state_dict(best_state)
    model.cpu().eval()
    export_torchscript(model, str(out_dir / 'model.ts'))
    ts_acc = -1.0
    try:
        ts = torch.jit.load(str(out_dir / 'model.ts'), map_location='cpu')
        ts.eval()
        xva_c = xva.cpu()
        yva_c = yva.cpu()
        cc = 0
        tot = 0
        with torch.no_grad():
            for i in range(0, n_va, 500):
                xb = xva_c[i:i + 500].float().div_(255.0)
                yb = yva_c[i:i + 500]
                lg = ts(xb)
                if not bool(torch.isfinite(lg).all()):
                    print('[warn] non-finite TS logits', flush=True)
                cc += int((lg.argmax(1) == yb).sum())
                tot += int(yb.numel())
        ts_acc = cc / max(tot, 1) if tot > 0 else -1.0
    except Exception as e:
        print('[warn] ts check failed: ' + repr(e), flush=True)
    elapsed = time.time() - t0
    metrics = {
        'epochs': int(a.epochs),
        'total_steps': int(total_steps),
        'steps_per_epoch': int(steps_per_epoch),
        'internal_checks': int(checks),
        'selected_step': int(best_step),
        'selected_epoch': int(best_epoch),
        'selected_time_s': round(float(best_time), 1),
        'val_loss': round(float(best_loss), 5),
        'val_acc': round(float(best_acc), 5),
        'ts_val_acc': round(float(ts_acc), 5),
        'params': n_params,
        'train_n': n_tr,
        'val_n': n_va,
        'seconds': round(float(elapsed), 1),
        'mixup_alpha': float(a.mixup_alpha),
        'cutmix_alpha': float(a.cutmix_alpha),
        'mix_prob': float(a.mix_prob),
        'mix_switch_prob': float(a.mix_switch_prob),
    }
    (out_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    print('DONE ' + json.dumps(metrics), flush=True)


if __name__ == '__main__':
    main()
