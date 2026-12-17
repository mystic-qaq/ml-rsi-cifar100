import argparse, copy, csv, json, math, os, random, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from model import ResNetCIFAR


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_init(path, width=64, blocks=2, dropout=0.0):
    ts = torch.jit.load(path, map_location='cpu')
    base = ResNetCIFAR(num_classes=100, width=width, blocks=blocks, dropout=dropout)
    bsd = base.state_dict()
    tsd = ts.state_dict()
    out = {}
    for k in bsd:
        c = [tk for tk in tsd if tk == k or tk.endswith('.' + k)]
        if len(c) == 1:
            out[k] = tsd[c[0]]
    if len(out) != len(bsd):
        raise RuntimeError('state dict match %d/%d' % (len(out), len(bsd)))
    base.load_state_dict(out, strict=True)
    return base


def random_crop(x, pad=4):
    B, C, H, W = x.shape
    xp = F.pad(x, (pad, pad, pad, pad))
    u = xp.unfold(2, H, 1).unfold(3, W, 1)
    iy = torch.randint(0, 2 * pad + 1, (B,), device=x.device)
    ix = torch.randint(0, 2 * pad + 1, (B,), device=x.device)
    b = torch.arange(B, device=x.device)
    out = u[b, :, iy, ix]
    assert tuple(out.shape) == (B, C, H, W), tuple(out.shape)
    return out


def random_flip(x):
    B = x.size(0)
    m = torch.rand(B, device=x.device) < 0.5
    if bool(m.any()):
        x = torch.where(m[:, None, None, None], x.flip(-1), x)
    return x


def cutout(x, size=8, p=0.5):
    B, C, H, W = x.shape
    m = torch.rand(B, device=x.device) < p
    if not bool(m.any()):
        return x
    cy = torch.randint(0, H, (B,), device=x.device)
    cx = torch.randint(0, W, (B,), device=x.device)
    yy = torch.arange(H, device=x.device).view(1, H, 1)
    xx = torch.arange(W, device=x.device).view(1, 1, W)
    half = size // 2
    y1 = (cy - half).view(B, 1, 1)
    y2 = (cy + half).view(B, 1, 1)
    x1 = (cx - half).view(B, 1, 1)
    x2 = (cx + half).view(B, 1, 1)
    box = (yy >= y1) & (yy < y2) & (xx >= x1) & (xx < x2) & m.view(B, 1, 1)
    return x.masked_fill(box.unsqueeze(1), 0.0)


def augment(x):
    x = random_crop(x, 4)
    x = random_flip(x)
    x = cutout(x, 8, 0.5)
    return x


class TTAWrapper(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return 0.5 * (self.m(x) + self.m(x.flip(-1)))


def ema_update(ema, model, decay):
    with torch.no_grad():
        for ep, p in zip(ema.parameters(), model.parameters()):
            ep.mul_(decay).add_(p, alpha=1.0 - decay)
        for eb, b in zip(ema.buffers(), model.buffers()):
            if eb.is_floating_point():
                eb.mul_(decay).add_(b, alpha=1.0 - decay)
            else:
                eb.copy_(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default='/out')
    ap.add_argument('--data', default='/data')
    ap.add_argument('--init', default='runs/r4/model.ts')
    ap.add_argument('--epochs', type=int, default=150)
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--lr', type=float, default=0.02)
    ap.add_argument('--wd', type=float, default=5e-4)
    ap.add_argument('--warmup-epochs', type=int, default=2)
    ap.add_argument('--mix-prob', type=float, default=0.4)
    ap.add_argument('--mixup-alpha', type=float, default=0.8)
    ap.add_argument('--cutmix-alpha', type=float, default=1.0)
    ap.add_argument('--ls', type=float, default=0.1)
    ap.add_argument('--ema-decay', type=float, default=0.999)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()

    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device('cpu' if args.smoke or not torch.cuda.is_available() else 'cuda:0')
    init_path = args.init if os.path.isabs(args.init) else os.path.join(ROOT, args.init)
    model = load_init(init_path).to(device)
    model.train()

    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                          weight_decay=args.wd, nesterov=True)

    if args.smoke:
        N = 8
        bs = 4
        total_epochs = 1
        images_u8 = torch.randint(0, 256, (N, 3, 32, 32), dtype=torch.uint8, device=device)
        labels_all = torch.randint(0, 100, (N,), dtype=torch.long, device=device)
    else:
        d = np.load(os.path.join(args.data, 'train.npz'))
        images_u8 = torch.from_numpy(d['images']).permute(0, 3, 1, 2).contiguous().to(device)
        labels_all = torch.from_numpy(d['labels']).long().to(device)
        N = int(images_u8.size(0))
        bs = args.batch_size
        total_epochs = args.epochs

    steps_per_epoch = N // bs
    total_steps = total_epochs * steps_per_epoch
    warmup_steps = int(args.warmup_epochs * steps_per_epoch)
    print('start device=%s N=%d bs=%d epochs=%d steps=%d init=%s params=%d' % (
        device, N, bs, total_epochs, total_steps, init_path,
        sum(p.numel() for p in model.parameters())), flush=True)

    t0 = time.time()
    step = 0
    rows = []
    last_loss = 0.0
    last_acc = 0.0
    lr = args.lr
    for epoch in range(total_epochs):
        model.train()
        perm = torch.randperm(N, device=device)
        ep_loss = 0.0
        ep_acc = 0.0
        nb = 0
        for it in range(steps_per_epoch):
            idx = perm[it * bs:(it + 1) * bs]
            x = images_u8[idx].float().div_(255.0)
            y = labels_all[idx]
            x = augment(x)

            use_mix = np.random.rand() < args.mix_prob
            lam = 1.0
            y2 = y
            if use_mix:
                perm2 = torch.randperm(x.size(0), device=device)
                y2 = y[perm2]
                if np.random.rand() < 0.5:
                    lam = float(np.random.beta(args.mixup_alpha, args.mixup_alpha))
                    x = lam * x + (1.0 - lam) * x[perm2]
                else:
                    lam = float(np.random.beta(args.cutmix_alpha, args.cutmix_alpha))
                    cut_rat = math.sqrt(max(0.0, 1.0 - lam))
                    cw = int(32 * cut_rat)
                    ch = int(32 * cut_rat)
                    cx = int(np.random.randint(0, 32))
                    cy = int(np.random.randint(0, 32))
                    x1 = max(0, cx - cw // 2)
                    x2 = min(32, cx + cw // 2)
                    y1 = max(0, cy - ch // 2)
                    y2b = min(32, cy + ch // 2)
                    if x2 > x1 and y2b > y1:
                        src = x[perm2].clone()
                        x[:, :, y1:y2b, x1:x2] = src[:, :, y1:y2b, x1:x2]
                        lam = 1.0 - float((x2 - x1) * (y2b - y1)) / (32.0 * 32.0)
                    else:
                        lam = 1.0

            if step < warmup_steps:
                lr = args.lr * float(step + 1) / max(1, warmup_steps)
            else:
                prog = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
                prog = min(1.0, max(0.0, prog))
                lr = 0.5 * args.lr * (1.0 + math.cos(math.pi * prog))
            for g in opt.param_groups:
                g['lr'] = lr

            opt.zero_grad(set_to_none=True)
            out = model(x)
            loss = lam * F.cross_entropy(out, y, label_smoothing=args.ls)
            if use_mix and lam < 1.0:
                loss = loss + (1.0 - lam) * F.cross_entropy(out, y2, label_smoothing=args.ls)
            loss.backward()
            opt.step()
            ema_update(ema, model, args.ema_decay)

            acc = float((out.argmax(1) == y).float().mean().item())
            ep_loss += float(loss.item())
            ep_acc += acc
            nb += 1
            last_loss = float(loss.item())
            last_acc = acc
            step += 1

        ep_loss /= max(1, nb)
        ep_acc /= max(1, nb)
        rows.append((epoch + 1, step, round(ep_loss, 4), round(ep_acc, 4), round(lr, 5)))
        if args.smoke or (epoch + 1) % 10 == 0 or epoch + 1 == total_epochs:
            print('epoch %d/%d step %d loss %.4f acc %.4f lr %.5f elapsed %.1fs' % (
                epoch + 1, total_epochs, step, ep_loss, ep_acc, lr, time.time() - t0), flush=True)

    ema.eval()
    ema_cpu = ema.to('cpu')
    wrap = TTAWrapper(ema_cpu).eval()
    dummy = torch.rand(4, 3, 32, 32)
    with torch.no_grad():
        ref = wrap(dummy)
    traced = torch.jit.trace(wrap, dummy)
    out_path = os.path.join(args.out_dir, 'model.ts')
    traced.save(out_path)
    loaded = torch.jit.load(out_path)
    loaded.eval()
    with torch.no_grad():
        out2 = loaded(dummy)
    max_diff = float((out2 - ref).abs().max().item())
    finite = bool(torch.isfinite(out2).all().item())
    shape_ok = bool(tuple(out2.shape) == (4, 100))
    print('exported %s size=%.2fMB max_diff=%.8f finite=%s shape_ok=%s' % (
        out_path, os.path.getsize(out_path) / 1e6, max_diff, finite, shape_ok), flush=True)

    with open(os.path.join(args.out_dir, 'train_log.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['epoch', 'step', 'train_loss', 'train_acc', 'lr'])
        w.writerows(rows)

    metrics = {
        'epochs': int(total_epochs),
        'planned_epochs': int(total_epochs),
        'internal_checks': 0,
        'optimizer_steps': int(step),
        'selected_step': int(step),
        'selected_epoch': int(total_epochs),
        'params': int(sum(p.numel() for p in model.parameters())),
        'init_from': args.init,
        'train_loss_last': round(last_loss, 4),
        'train_acc_last': round(last_acc, 4),
        'export_max_diff': max_diff,
        'tta': {'evaluated': False, 'used': True, 'note': 'horizontal flip TTA fixed inside exported TorchScript'},
        'selection_rule': 'full 45k training pool, no holdout; fixed final-epoch EMA weights',
        'config': {
            'epochs': int(total_epochs), 'batch_size': int(bs), 'lr': args.lr, 'wd': args.wd,
            'warmup_epochs': args.warmup_epochs, 'mix_prob': args.mix_prob,
            'mixup_alpha': args.mixup_alpha, 'cutmix_alpha': args.cutmix_alpha,
            'label_smoothing': args.ls, 'ema_decay': args.ema_decay, 'seed': args.seed,
            'width': 64, 'blocks': 2, 'dropout': 0.0,
        },
    }
    with open(os.path.join(args.out_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    print('metrics', json.dumps(metrics), flush=True)


if __name__ == '__main__':
    main()
