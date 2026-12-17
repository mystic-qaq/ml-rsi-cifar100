#!/usr/bin/env python
# -*- coding: utf-8 -*-
import argparse, contextlib, json, math, os, random, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class SEBlock(nn.Module):
    def __init__(self, ch, reduction=16):
        super().__init__()
        hidden = max(1, ch // reduction)
        self.fc1 = nn.Conv2d(ch, hidden, 1)
        self.fc2 = nn.Conv2d(hidden, ch, 1)
    def forward(self, x):
        s = F.adaptive_avg_pool2d(x, 1)
        s = F.relu(self.fc1(s), inplace=True)
        s = torch.sigmoid(self.fc2(s))
        return x * s

class BasicBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, reduction=16):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SEBlock(out_ch, reduction)
        if stride != 1 or in_ch != out_ch:
            self.downsample = nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride, bias=False), nn.BatchNorm2d(out_ch))
        else:
            self.downsample = nn.Identity()
    def forward(self, x):
        identity = self.downsample(x)
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out = out + identity
        return F.relu(out, inplace=True)

class SEResNet(nn.Module):
    def __init__(self, width=48, blocks=(2, 2, 2, 2), num_classes=100, reduction=16):
        super().__init__()
        self.width = width
        self.blocks = tuple(blocks)
        self.num_classes = num_classes
        self.reduction = reduction
        self.register_buffer('norm_mean', torch.tensor([0.5071, 0.4867, 0.4408]).view(1, 3, 1, 1))
        self.register_buffer('norm_std', torch.tensor([0.2675, 0.2565, 0.2761]).view(1, 3, 1, 1))
        w = width
        self.in_ch = w
        self.stem = nn.Sequential(nn.Conv2d(3, w, 3, 1, 1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True))
        self.layer1 = self._make_layer(w, blocks[0], 1)
        self.layer2 = self._make_layer(w * 2, blocks[1], 2)
        self.layer3 = self._make_layer(w * 4, blocks[2], 2)
        self.layer4 = self._make_layer(w * 8, blocks[3], 2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(w * 8, num_classes)
        self._init_weights()
    def _make_layer(self, ch, num_blocks, stride):
        layers = []
        for i in range(num_blocks):
            s = stride if i == 0 else 1
            layers.append(BasicBlock(self.in_ch, ch, s, self.reduction))
            self.in_ch = ch
        return nn.Sequential(*layers)
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.01)
                nn.init.zeros_(m.bias)
    def forward(self, x):
        x = (x - self.norm_mean) / self.norm_std
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)

def _fuse_conv_bn(conv, bn):
    fused = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, stride=conv.stride, padding=conv.padding, dilation=conv.dilation, groups=conv.groups, bias=True)
    fused.to(conv.weight.device)
    with torch.no_grad():
        inv = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        fused.weight.copy_(conv.weight * inv.view(-1, 1, 1, 1))
        fused.bias.copy_(bn.bias - bn.running_mean * inv)
    return fused

def fuse_bn(model):
    model.eval()
    model.stem[0] = _fuse_conv_bn(model.stem[0], model.stem[1])
    model.stem[1] = nn.Identity()
    for layer in [model.layer1, model.layer2, model.layer3, model.layer4]:
        for blk in layer:
            blk.conv1 = _fuse_conv_bn(blk.conv1, blk.bn1)
            blk.bn1 = nn.Identity()
            blk.conv2 = _fuse_conv_bn(blk.conv2, blk.bn2)
            blk.bn2 = nn.Identity()
            if isinstance(blk.downsample, nn.Sequential):
                blk.downsample[0] = _fuse_conv_bn(blk.downsample[0], blk.downsample[1])
                blk.downsample[1] = nn.Identity()
    return model

class FlipTTAEnsemble(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.a = a
        self.b = b
    def forward(self, x):
        xf = torch.flip(x, [3])
        return 0.25 * (self.a(x) + self.a(xf) + self.b(x) + self.b(xf))

def get_autocast(use_amp):
    if not use_amp:
        return contextlib.nullcontext()
    try:
        return torch.amp.autocast('cuda', dtype=torch.float16)
    except Exception:
        return torch.cuda.amp.autocast(dtype=torch.float16)

def make_scaler(use_amp):
    try:
        return torch.amp.GradScaler('cuda', enabled=use_amp)
    except Exception:
        return torch.cuda.amp.GradScaler(enabled=use_amp)
