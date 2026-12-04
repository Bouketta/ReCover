"""Networks: Dinomaly (official code) and the WideResNet-50 feature extractor of PatchCore.

The Dinomaly forward pass is split in two parts so that each stage can be timed:
    encoder  ->  z  (patch features used by every memory)
    decoder  ->  R  (reconstruction error of Dinomaly)
"""
import os
import sys
from functools import partial
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

TARGET_LAYERS = [2, 3, 4, 5, 6, 7, 8, 9]
GROUPS = [[0, 1, 2, 3], [4, 5, 6, 7]]


def _import_dinomaly(cfg):
    """Import the official repo. Its weight cache is placed in work/backbones/weights."""
    repo = str(Path(cfg["paths"]["dinomaly_repo"]).resolve())
    if repo not in sys.path:
        sys.path.insert(0, repo)
    cfg["work"].mkdir(parents=True, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(cfg["work"])                          # vit_encoder creates ./backbones/weights at import
    try:
        from models import vit_encoder
        from models.uad import ViTill
        from models.vision_transformer import Block, bMlp, LinearAttention2
        from dinov1.utils import trunc_normal_
    finally:
        os.chdir(cwd)
    vit_encoder._WEIGHTS_DIR = str((cfg["work"] / "backbones" / "weights").resolve())
    return vit_encoder, ViTill, Block, bMlp, LinearAttention2, trunc_normal_


def build_dinomaly(cfg):
    """Dinomaly with the official settings (DINOv2-R ViT-B/14, 8 decoder blocks, linear attention)."""
    vit_encoder, ViTill, Block, bMlp, LinearAttention2, trunc_normal_ = _import_dinomaly(cfg)
    encoder = vit_encoder.load("dinov2reg_vit_base_14")
    dim, heads = 768, 12
    bottleneck = nn.ModuleList([bMlp(dim, dim * 4, dim, drop=0.2)])
    decoder = nn.ModuleList([Block(dim=dim, num_heads=heads, mlp_ratio=4., qkv_bias=True,
                                   norm_layer=partial(nn.LayerNorm, eps=1e-8), attn=LinearAttention2)
                             for _ in range(8)])
    model = ViTill(encoder=encoder, bottleneck=bottleneck, decoder=decoder, target_layers=TARGET_LAYERS,
                   mask_neighbor_size=0, fuse_layer_encoder=GROUPS, fuse_layer_decoder=GROUPS)
    for m in nn.ModuleList([bottleneck, decoder]).modules():
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.01, a=-0.03, b=0.03)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
    return model


def trainable(model):
    return nn.ModuleList([model.bottleneck, model.decoder])


def save_dinomaly(model, path):
    """Only the trained part is saved (the frozen encoder is reloaded from DINOv2)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v for k, v in model.state_dict().items() if not k.startswith("encoder.")}, path)


def load_dinomaly(cfg, ds, device):
    model = build_dinomaly(cfg)
    path = cfg["work"] / "models" / f"{ds}.pth"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `python train.py --dataset {ds}` first.")
    missing, _ = model.load_state_dict(torch.load(path, map_location="cpu"), strict=False)
    assert all(k.startswith("encoder.") for k in missing), "decoder weights are missing"
    return model.to(device).eval()


# ----------------------------------------------------------------------------- Dinomaly, split in two
def _fuse(feats):
    return torch.stack(feats, dim=1).mean(dim=1)


def encode(model, x):
    """Encoder up to block 9. Returns the 8 hidden states (tokens included) and z [B, L, 768] (unit norm)."""
    enc = model.encoder
    h = enc.prepare_tokens(x)
    hidden = []
    for i, blk in enumerate(enc.blocks):
        if i > TARGET_LAYERS[-1]:
            break
        h = blk(h)
        if i in TARGET_LAYERS:
            hidden.append(h)
    skip = 1 + enc.num_register_tokens
    en = [_fuse([hidden[i] for i in g])[:, skip:] for g in GROUPS]
    z = F.normalize(_fuse(en), dim=-1)
    return hidden, en, z


def decode(model, hidden, en):
    """Bottleneck + decoder. Returns R [B, L]: mean over groups of 1 - cos(encoder, decoder)."""
    h = _fuse(hidden)
    for blk in model.bottleneck:
        h = blk(h)
    out = []
    for blk in model.decoder:
        h = blk(h, attn_mask=None)
        out.append(h)
    out = out[::-1]
    skip = 1 + model.encoder.num_register_tokens
    de = [_fuse([out[i] for i in g])[:, skip:] for g in GROUPS]
    return torch.stack([1 - F.cosine_similarity(e, d, dim=-1) for e, d in zip(en, de)]).mean(0)


@torch.no_grad()
def dinomaly_patches(model, x, with_R=True):
    hidden, en, z = encode(model, x)
    R = decode(model, hidden, en) if with_R else None
    return z, R


@torch.no_grad()
def extract(model, loader, device, with_R=True):
    """All patches of a set of images: z [N, L, D] fp16 on CPU, R [N, L] fp32 on CPU."""
    Z, R = [], []
    for x in loader:
        z, r = dinomaly_patches(model, x.to(device, non_blocking=True), with_R)
        Z.append(z.half().cpu())
        if with_R:
            R.append(r.float().cpu())
    return torch.cat(Z), (torch.cat(R) if with_R else None)


# ----------------------------------------------------------------------------- PatchCore features
class WideResNetPatches(nn.Module):
    """PatchCore features: WRN-50 layer2 + layer3, 3x3 local average, 1536 -> 1024 dimensions."""

    def __init__(self, dim=1024):
        super().__init__()
        import torchvision
        net = torchvision.models.wide_resnet50_2(weights="IMAGENET1K_V1")
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1)
        self.layer2, self.layer3, self.dim = net.layer2, net.layer3, dim

    @torch.no_grad()
    def forward(self, x):
        f2 = self.layer2(self.stem(x))
        f3 = self.layer3(f2)
        f2 = F.avg_pool2d(f2, 3, 1, 1)
        f3 = F.interpolate(F.avg_pool2d(f3, 3, 1, 1), size=f2.shape[-2:], mode="bilinear", align_corners=False)
        B, _, H, W = f2.shape
        feats = [f.permute(0, 2, 3, 1).reshape(B * H * W, 1, -1) for f in (f2, f3)]
        feats = torch.cat([F.adaptive_avg_pool1d(f, self.dim) for f in feats], dim=1)     # [BHW, 2, 1024]
        feats = F.adaptive_avg_pool1d(feats.reshape(B * H * W, 1, -1), self.dim)          # [BHW, 1, 1024]
        return feats.reshape(B, H * W, self.dim)
