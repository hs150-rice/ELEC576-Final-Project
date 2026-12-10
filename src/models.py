"""Clock readers: torchvision backbones with an hour and a minute head, a small CNN trained from
scratch, and the It's About Time model (spatial transformer + 720 way classifier)."""
from __future__ import annotations

import random

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

from utils import WEIGHTS

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class Reader(nn.Module):
    """Backbone + head. head='two': 12 hour and 60 minute logits; head='joint': 720 logits."""

    def __init__(self, arch: str, head: str = "two", pretrained: bool = True):
        super().__init__()
        self.arch, self.head = arch, head
        self.normalize = True
        if arch == "resnet18":
            m = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
            dim = m.fc.in_features
            m.fc = nn.Identity()
        elif arch == "resnet50":
            m = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
            dim = m.fc.in_features
            m.fc = nn.Identity()
        elif arch == "convnext_tiny":
            m = tvm.convnext_tiny(weights=tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None)
            dim = m.classifier[2].in_features
            m.classifier[2] = nn.Identity()
        elif arch == "mobilenet_v3_large":
            m = tvm.mobilenet_v3_large(weights=tvm.MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None)
            dim = m.classifier[0].in_features
            m.classifier = nn.Identity()
        elif arch == "smallcnn":
            m, dim = small_cnn(), 256
        else:
            raise ValueError(arch)
        self.backbone = m
        self.dropout = nn.Dropout(0.2)
        if head == "two":
            self.fc_h = nn.Linear(dim, 12)
            self.fc_m = nn.Linear(dim, 60)
        else:
            self.fc_t = nn.Linear(dim, 720)

    def forward(self, x):
        if self.normalize:
            x = (x - IMAGENET_MEAN.to(x)) / IMAGENET_STD.to(x)
        f = self.dropout(self.backbone(x))
        if self.head == "two":
            return {"h": self.fc_h(f), "m": self.fc_m(f)}
        return {"t": self.fc_t(f)}


def small_cnn() -> nn.Module:
    """Five convolutional blocks, about 1.9M parameters with the two heads, trained from scratch."""
    def block(cin, cout):
        return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                             nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                             nn.MaxPool2d(2))
    return nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 192), block(192, 256),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten())


def iat_warp(img, minv, sz=224):
    """Homography warp of It's About Time (utils.py), with the device taken from the input."""
    from kornia.geometry.transform import warp_perspective

    # Always in float32: under bfloat16 autocast the matrix products and the division by the
    # homogeneous coordinate inside warp_perspective lose enough precision to produce NaN in training.
    with torch.autocast(device_type=img.device.type, enabled=False):
        img, minv = img.float(), minv.float()
        s, t = sz / 2.0, 1.0
        a = torch.tensor([[s, 0, t * s], [0, s, t * s], [0, 0, 1]], device=img.device, dtype=img.dtype)
        b = torch.tensor([[1 / s, 0, -t], [0, 1 / s, -t], [0, 0, 1]], device=img.device, dtype=img.dtype)
        return warp_perspective(img, a @ minv @ b, (sz, sz))


class Float32Linear(nn.Linear):
    """Linear layer that stays in float32 under autocast (same state dict keys as nn.Linear)."""

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            return F.linear(x.float(), self.weight, self.bias)


class IAT(nn.Module):
    """It's About Time: a ResNet-50 predicts a homography that unwarps the clock, a second ResNet-50
    classifies the unwarped image into 720 times. Inputs are RGB in [0, 1] without normalization."""

    def __init__(self, init: str = "released"):
        super().__init__()
        self.arch, self.head, self.normalize = "iat", "joint", False
        imagenet = tvm.ResNet50_Weights.IMAGENET1K_V1 if init == "imagenet" else None
        self.stn = tvm.resnet50(weights=imagenet)
        self.stn.fc = Float32Linear(2048, 8)
        self.cls = tvm.resnet50(weights=imagenet)
        self.cls.fc = nn.Linear(2048, 720)
        if init == "imagenet":
            # start the spatial transformer at the identity homography
            nn.init.zeros_(self.stn.fc.weight)
            with torch.no_grad():
                self.stn.fc.bias.copy_(torch.tensor([1.0, 0, 0, 0, 1.0, 0, 0, 0]))
        if init == "released":
            self.cls.load_state_dict(torch.load(WEIGHTS / "full+++.pth", map_location="cpu"))
            self.stn.load_state_dict(torch.load(WEIGHTS / "full+++_st.pth", map_location="cpu"))
        self.random_unwarp = True

    def unwarp(self, x):
        st = self.stn(x)
        minv = torch.cat([st, torch.ones(len(x), 1, device=x.device, dtype=st.dtype)], 1).reshape(-1, 3, 3)
        return iat_warp(x, minv.float())

    def forward(self, x):
        x_ = self.unwarp(x)
        if self.training and self.random_unwarp and random.random() < 0.5:
            # the authors feed the warped or the original image with probability 0.5 during training
            return {"t": self.cls(x)}
        return {"t": self.cls(x_)}


def build(arch: str, head: str = "two", pretrained: bool = True) -> nn.Module:
    if arch == "iat":
        return IAT("released")
    if arch == "iat_imagenet":
        return IAT("imagenet")
    return Reader(arch, head, pretrained)


def decode(out: dict):
    """Logits -> (hour, minute, confidence)."""
    if "t" in out:
        p = out["t"].float().softmax(1)
        conf, t = p.max(1)
        return t // 60, t % 60, conf
    ph = out["h"].float().softmax(1)
    pm = out["m"].float().softmax(1)
    ch, h = ph.max(1)
    cm, m = pm.max(1)
    return h, m, ch * cm


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
