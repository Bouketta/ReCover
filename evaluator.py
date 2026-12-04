"""Turns patch scores into image scores and metrics (identical for every method)."""
import numpy as np

from data import load_masks
from metrics import decision_changes, image_metrics, label_regions, pixel_metrics, postprocess

CROP_DINO = 392
N_EXAMPLES = 6


class Evaluator:
    """One row of metrics per configuration; the image scores of every row are kept in `scores`."""

    def __init__(self, cfg, ds, cat, test, device, resize=448, crop=CROP_DINO):
        self.ev, self.device = cfg["evaluation"], device
        self.labels = np.array([t["label"] for t in test])
        self.both = self.labels.min() != self.labels.max()
        self.masks = load_masks(test, self.ev["map_size"], resize, crop)      # same geometry as the detector
        self.regions, self.n_regions = label_regions(self.masks)
        self.base = {"dataset": ds, "category": cat}
        self.rows, self.scores, self.maps = [], {}, {}
        anom, norm = np.where(self.labels == 1)[0], np.where(self.labels == 0)[0]
        self.examples = np.concatenate([anom[:N_EXAMPLES - 2], norm[:2]])
        self.ref = None                                          # detector alone: scores and CAL threshold

    def __call__(self, name, s_test, s_cal, crop=CROP_DINO, pixel=True, keep_maps=False, **info):
        maps, img = postprocess(s_test, crop, self.ev, self.device)
        _, img_cal = postprocess(s_cal, crop, self.ev, self.device)
        row = {**self.base, "method": name, **info, **image_metrics(img, self.labels, img_cal, self.ev)}
        if pixel:
            row.update(pixel_metrics(maps, self.masks, self.regions, self.n_regions, self.ev, self.device))
        if self.ref is None:
            self.ref = (img, row["threshold_cal"])
        elif self.both:
            row.update(decision_changes(*self.ref, img, row["threshold_cal"], self.labels, "cal_"))
        if keep_maps:
            self.maps[f"{name}|{info.get('mode', '')}"] = maps[self.examples]
        self.rows.append(row)
        self.scores[f"{name}|{info.get('mode', '')}|{info.get('seed', '')}|{info.get('size', '')}"] = img
        return row
