"""RD4AD — Anomaly Detection via Reverse Distillation from One-Class Embedding (Deng & Li, CVPR 2022).

Official architecture and recipe (github.com/hq-deng/RD4AD), one model per category:
  encoder  WideResNet-50-2 (ImageNet, frozen): layer1 / layer2 / layer3
  OCBE     one-class bottleneck embedding (multi-scale fusion + ResNet stage), trained
  decoder  reverse WideResNet (transposed convolutions), trained
  loss     sum over the 3 scales of mean(1 - cos(encoder, decoder)), features flattened per image
  recipe   Adam lr 0.005, betas (0.5, 0.999), batch 16, 200 epochs

Input: resize 293, centre crop 256 (same field of view as Dinomaly: crop / resize = 0.875).
For ReCover the outputs are put on a 32 x 32 patch grid (1024 patches):
  R  sum over the 3 scales of 1 - cos(encoder, decoder) (the official anomaly map), resampled to 32 x 32
  z  encoder layer2 + layer3, 3x3 local average, 384 + 384 dimensions, unit norm (the encoder of the detector)

    python rd4ad.py --dataset mvtec                 # trains every category -> work/models/rd4ad/<ds>_<cat>.pth
    python rd4ad.py --dataset openad --max-iters 20000
"""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.resnet import Bottleneck

RD_RESIZE, RD_CROP, GRID = 293, 256, 32
WIDTH = 128                                     # wide ResNet: width_per_group = 64 * 2


def conv3x3(i, o, stride=1):
    return nn.Conv2d(i, o, 3, stride, 1, bias=False)


def conv1x1(i, o, stride=1):
    return nn.Conv2d(i, o, 1, stride, bias=False)


class OCBE(nn.Module):
    """One-class bottleneck embedding (BN_layer of the official code)."""

    def __init__(self):
        super().__init__()
        self.conv1, self.bn1 = conv3x3(256, 512, 2), nn.BatchNorm2d(512)
        self.conv2, self.bn2 = conv3x3(512, 1024, 2), nn.BatchNorm2d(1024)
        self.conv3, self.bn3 = conv3x3(512, 1024, 2), nn.BatchNorm2d(1024)
        self.relu = nn.ReLU(inplace=True)
        down = nn.Sequential(conv1x1(3072, 2048, 2), nn.BatchNorm2d(2048))
        self.bn_layer = nn.Sequential(Bottleneck(3072, 512, 2, down, base_width=WIDTH),
                                      Bottleneck(2048, 512, base_width=WIDTH),
                                      Bottleneck(2048, 512, base_width=WIDTH))

    def forward(self, f):
        l1 = self.relu(self.bn2(self.conv2(self.relu(self.bn1(self.conv1(f[0]))))))
        l2 = self.relu(self.bn3(self.conv3(f[1])))
        return self.bn_layer(torch.cat([l1, l2, f[2]], 1))


class DeBottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, upsample=None):
        super().__init__()
        width = int(planes * WIDTH / 64)
        self.conv1, self.bn1 = conv1x1(inplanes, width), nn.BatchNorm2d(width)
        self.conv2 = (nn.ConvTranspose2d(width, width, 2, stride, bias=False) if stride == 2
                      else conv3x3(width, width))
        self.bn2 = nn.BatchNorm2d(width)
        self.conv3, self.bn3 = conv1x1(width, planes * 4), nn.BatchNorm2d(planes * 4)
        self.relu, self.upsample = nn.ReLU(inplace=True), upsample

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return self.relu(out + (self.upsample(x) if self.upsample is not None else x))


class Decoder(nn.Module):
    """Reverse WideResNet-50-2: 2048 @ 8x8 -> 1024 @ 16, 512 @ 32, 256 @ 64."""

    def __init__(self):
        super().__init__()
        self.inplanes = 2048
        self.layer1, self.layer2, self.layer3 = self._make(256, 3), self._make(128, 4), self._make(64, 6)

    def _make(self, planes, blocks):
        up = nn.Sequential(nn.ConvTranspose2d(self.inplanes, planes * 4, 2, 2, bias=False), nn.BatchNorm2d(planes * 4))
        layers = [DeBottleneck(self.inplanes, planes, 2, up)]
        self.inplanes = planes * 4
        layers += [DeBottleneck(self.inplanes, planes) for _ in range(blocks - 1)]
        return nn.Sequential(*layers)

    def forward(self, x):
        a = self.layer1(x)
        b = self.layer2(a)
        c = self.layer3(b)
        return [c, b, a]


def _init(module):
    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)


class RD4AD(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        import torchvision
        net = torchvision.models.wide_resnet50_2(weights="IMAGENET1K_V1" if pretrained else None)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.enc1, self.enc2, self.enc3 = net.layer1, net.layer2, net.layer3
        for p in [*self.stem.parameters(), *self.enc1.parameters(), *self.enc2.parameters(), *self.enc3.parameters()]:
            p.requires_grad_(False)
        self.bn, self.decoder = OCBE(), Decoder()
        _init(self.bn)
        _init(self.decoder)

    def train(self, mode=True):                 # the encoder always stays in eval mode
        super().train(mode)
        for m in (self.stem, self.enc1, self.enc2, self.enc3):
            m.eval()
        return self

    def encode(self, x):
        f1 = self.enc1(self.stem(x))
        f2 = self.enc2(f1)
        return [f1, f2, self.enc3(f2)]

    def decode(self, enc):
        return self.decoder(self.bn(enc))

    def forward(self, x):
        enc = self.encode(x)
        return enc, self.decode(enc)

    def trainable(self):
        return nn.ModuleList([self.bn, self.decoder])


def rd_loss(enc, dec):
    return sum(torch.mean(1 - F.cosine_similarity(e.flatten(1), d.flatten(1))) for e, d in zip(enc, dec))


def to_grid(m, size=GRID):
    """[B, H, W] map -> [B, size, size]: area average when shrinking, bilinear when enlarging."""
    m = m[:, None]
    m = F.adaptive_avg_pool2d(m, size) if m.shape[-1] >= size else F.interpolate(m, size=size, mode="bilinear",
                                                                                   align_corners=False)
    return m[:, 0]


def patch_z(enc, dim=384):
    """Patch descriptors from the RD4AD encoder: layer2 + layer3, 3x3 average, [B, 1024, 768], unit norm."""
    f2 = F.avg_pool2d(enc[1], 3, 1, 1)
    f3 = F.interpolate(F.avg_pool2d(enc[2], 3, 1, 1), size=f2.shape[-2:], mode="bilinear", align_corners=False)
    f2, f3 = to_grid_feat(f2), to_grid_feat(f3)
    B, _, H, W = f2.shape
    parts = [F.adaptive_avg_pool1d(f.permute(0, 2, 3, 1).reshape(B * H * W, 1, -1), dim) for f in (f2, f3)]
    z = torch.cat(parts, dim=-1).reshape(B, H * W, 2 * dim)
    return F.normalize(z, dim=-1)


def to_grid_feat(f, size=GRID):
    return f if f.shape[-1] == size else F.interpolate(f, size=size, mode="bilinear", align_corners=False)


def patch_R(enc, dec):
    """Official anomaly map (sum over scales of 1 - cos), on the 32 x 32 grid: [B, 1024]."""
    maps = [to_grid(1 - F.cosine_similarity(e, d, dim=1)) for e, d in zip(enc, dec)]
    return torch.stack(maps).sum(0).flatten(1)


# ----------------------------------------------------------------------------- training
def model_path(cfg, ds, cat):
    return cfg["work"] / "models" / "rd4ad" / f"{ds}_{cat}.pth"


def load_rd4ad(cfg, ds, cat, device):
    path = model_path(cfg, ds, cat)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `python rd4ad.py --dataset {ds}` first.")
    model = RD4AD()
    model.trainable().load_state_dict(torch.load(path, map_location="cpu"))
    return model.to(device).eval()


def train_category(cfg, ds, cat, device, epochs=200, max_iters=None, log=print):
    from data import get_split, image_transform, loader
    torch.manual_seed(cfg["runtime"]["seed"])
    paths = get_split(cfg, ds, cat)["train"]
    data = loader(cfg, paths, image_transform(RD_RESIZE, RD_CROP), shuffle=True, drop_last=len(paths) > 16)
    model = RD4AD().to(device)
    opt = torch.optim.Adam(model.trainable().parameters(), lr=0.005, betas=(0.5, 0.999))
    total = epochs * len(data) if max_iters is None else min(epochs * len(data), max_iters)
    it, t0 = 0, time.time()
    model.train()
    while it < total:
        losses = []
        for x in data:
            enc, dec = model(x.to(device, non_blocking=True))
            loss = rd_loss(enc, dec)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
            it += 1
            if it == total:
                break
        if it % max(1, 20 * len(data)) < len(data) or it == total:
            eta = (time.time() - t0) / it * (total - it) / 60
            log(f"  {ds}/{cat}: iter {it}/{total}  loss {np.mean(losses):.4f}  eta {eta:.1f} min")
    path = model_path(cfg, ds, cat)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.trainable().state_dict(), path)
    return path, (time.time() - t0) / 60


def main():
    from data import categories, load_config
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["mvtec", "visa", "openad"])
    ap.add_argument("--category", nargs="*")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--max-iters", type=int, help="optional cap on iterations per category (large categories)")
    ap.add_argument("--force", action="store_true", help="retrain even if the model exists")
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = cfg["runtime"].get("tf32", True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log_path = cfg["work"] / "logs" / f"train_rd4ad_{args.dataset}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a") as logf:
        def log(msg):
            print(msg, flush=True)
            logf.write(msg + "\n")
            logf.flush()
        for cat in args.category or categories(cfg, args.dataset):
            if model_path(cfg, args.dataset, cat).exists() and not args.force:
                log(f"{args.dataset}/{cat}: already trained")
                continue
            path, minutes = train_category(cfg, args.dataset, cat, device, args.epochs, args.max_iters, log)
            log(f"{args.dataset}/{cat}: saved {path} ({minutes:.1f} min)")


if __name__ == "__main__":
    main()
