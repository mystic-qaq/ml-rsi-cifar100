import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)


class SE(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1, bias=True)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1, bias=True)

    def forward(self, x):
        s = x.mean(dim=(2, 3), keepdim=True)
        s = F.relu(self.fc1(s), inplace=True)
        s = torch.sigmoid(self.fc2(s))
        return x * s


class BasicBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, use_se=True):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SE(out_ch) if use_se else nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out = out + self.shortcut(x)
        return F.relu(out, inplace=True)


class ResNetSE(nn.Module):
    def __init__(self, width=36, num_classes=100, blocks=(2, 2, 2, 2), dropout=0.15, use_se=True):
        super().__init__()
        self.width = int(width)
        self.num_classes = int(num_classes)
        self.blocks = tuple(int(b) for b in blocks)
        self.dropout_p = float(dropout)
        self.use_se = bool(use_se)
        widths = [self.width * (2 ** i) for i in range(len(self.blocks))]
        self.stem = nn.Sequential(
            nn.Conv2d(3, self.width, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(self.width),
            nn.ReLU(inplace=True),
        )
        layers = []
        in_ch = self.width
        for i, (out_ch, n_blocks) in enumerate(zip(widths, self.blocks)):
            for j in range(n_blocks):
                stride = 2 if (i > 0 and j == 0) else 1
                layers.append(BasicBlock(in_ch if j == 0 else out_ch, out_ch, stride=stride, use_se=self.use_se))
            in_ch = out_ch
        self.stages = nn.Sequential(*layers)
        self.head_drop = nn.Dropout(self.dropout_p)
        self.fc = nn.Linear(widths[-1], self.num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.stages(x)
        x = x.mean(dim=(2, 3))
        x = self.head_drop(x)
        return self.fc(x)


def _fused_conv(conv, bn):
    fused = nn.Conv2d(
        conv.in_channels, conv.out_channels, conv.kernel_size,
        stride=conv.stride, padding=conv.padding, dilation=conv.dilation,
        groups=conv.groups, bias=True,
    )
    with torch.no_grad():
        w = conv.weight.detach()
        mean = bn.running_mean.detach()
        var = bn.running_var.detach()
        gamma = bn.weight.detach() if bn.weight is not None else torch.ones_like(mean)
        beta = bn.bias.detach() if bn.bias is not None else torch.zeros_like(mean)
        scale = gamma / torch.sqrt(var + float(bn.eps))
        fused.weight.copy_(w * scale.reshape(-1, 1, 1, 1))
        fused.bias.copy_(beta - mean * scale)
    return fused


@torch.no_grad()
def fuse_conv_bn(model):
    model = copy.deepcopy(model)
    stem = model.stem
    model.stem = nn.Sequential(_fused_conv(stem[0], stem[1]), nn.ReLU(inplace=True))
    for block in model.stages:
        block.conv1 = _fused_conv(block.conv1, block.bn1)
        block.bn1 = nn.Identity()
        block.conv2 = _fused_conv(block.conv2, block.bn2)
        block.bn2 = nn.Identity()
        if isinstance(block.shortcut, nn.Sequential):
            block.shortcut = _fused_conv(block.shortcut[0], block.shortcut[1])
    return model


class NormalizedExport(nn.Module):
    def __init__(self, model, mean=CIFAR100_MEAN, std=CIFAR100_STD):
        super().__init__()
        self.model = model
        self.register_buffer('mean', torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x):
        return self.model((x - self.mean) / self.std)


def export_torchscript(model, path, mean=CIFAR100_MEAN, std=CIFAR100_STD):
    model = copy.deepcopy(model).cpu().eval()
    fused = fuse_conv_bn(model)
    wrapper = NormalizedExport(fused, mean, std).eval()
    example = torch.rand(2, 3, 32, 32)
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, example)
        traced = torch.jit.freeze(traced)
    traced.save(str(path))
    return str(path)
