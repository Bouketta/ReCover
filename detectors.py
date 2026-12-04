"""One interface for the frozen detectors corrected by ReCover.

Each detector gives, for every patch of an image, a descriptor z (unit norm, from its own encoder) and its
reconstruction error R. The pipeline is split in encode() / decode() so that each stage can be timed.

    det = get_detector("dinomaly" | "rd4ad", cfg, device)
    det.load(dataset, category)
    Z, R = det.extract(paths)          # Z [N, L, D] fp16 CPU, R [N, L] fp32 CPU
"""
import torch

from data import image_transform, loader


class Dinomaly:
    name, crop, resize = "Dinomaly", 392, 448
    per_category = False                        # one multi-class model per dataset (official recipe)

    def __init__(self, cfg, device):
        self.cfg, self.device, self.model, self.key = cfg, device, None, None
        self.transform = image_transform()      # resize 448, crop 392 -> 28 x 28 = 784 patches

    def load(self, ds, cat=None, model_name=None):
        from networks import load_dinomaly
        key = model_name or ds
        if self.key != key:
            self.model, self.key = load_dinomaly(self.cfg, key, self.device), key
        return self

    def encode(self, x):
        from networks import encode
        hidden, en, z = encode(self.model, x)
        return (hidden, en), z

    def decode(self, state):
        from networks import decode
        return decode(self.model, *state)

    def drop_decoder(self):
        del self.model.bottleneck, self.model.decoder

    @torch.no_grad()
    def extract(self, paths, with_R=True):
        Z, R = [], []
        for x in loader(self.cfg, paths, self.transform):
            state, z = self.encode(x.to(self.device, non_blocking=True))
            Z.append(z.half().cpu())
            if with_R:
                R.append(self.decode(state).float().cpu())
        return torch.cat(Z), (torch.cat(R) if with_R else None)


class RD4ADDetector:
    name, per_category = "RD4AD", True

    def __init__(self, cfg, device):
        from rd4ad import RD_CROP, RD_RESIZE
        self.cfg, self.device, self.model, self.key = cfg, device, None, None
        self.crop, self.resize, self.transform = RD_CROP, RD_RESIZE, image_transform(RD_RESIZE, RD_CROP)   # 32 x 32 = 1024 patches

    def load(self, ds, cat=None, model_name=None):
        from rd4ad import load_rd4ad
        key = (ds, cat)
        if self.key != key:
            self.model, self.key = load_rd4ad(self.cfg, ds, cat, self.device), key
        return self

    def encode(self, x):
        from rd4ad import patch_z
        enc = self.model.encode(x)
        return enc, patch_z(enc)

    def decode(self, enc):
        from rd4ad import patch_R
        return patch_R(enc, self.model.decode(enc))

    def drop_decoder(self):
        del self.model.bn, self.model.decoder

    @torch.no_grad()
    def extract(self, paths, with_R=True):
        Z, R = [], []
        for x in loader(self.cfg, paths, self.transform):
            enc, z = self.encode(x.to(self.device, non_blocking=True))
            Z.append(z.half().cpu())
            if with_R:
                R.append(self.decode(enc).float().cpu())
        return torch.cat(Z), (torch.cat(R) if with_R else None)


def get_detector(name, cfg, device):
    return {"dinomaly": Dinomaly, "rd4ad": RD4ADDetector}[name](cfg, device)
