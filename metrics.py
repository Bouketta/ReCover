"""Anomaly maps, image scores and metrics (Dinomaly evaluation protocol).

Patch scores [N, h*h]  ->  map at the crop size (bilinear, align_corners=True)  ->  256 x 256
->  Gaussian filter (k = 5, sigma = 4)  ->  image score = mean of the top 1 % pixels.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

_trapz = getattr(np, "trapezoid", None) or np.trapz


def _gaussian(k, sigma, device):
    x = torch.arange(k, device=device, dtype=torch.float32) - (k - 1) / 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = (g[:, None] * g[None, :])
    return (g / g.sum())[None, None]


@torch.no_grad()
def postprocess(patch_scores, crop, ev, device="cuda", batch=64):
    """Returns maps [N, S, S] (float16, CPU) and image scores [N] (float64, numpy)."""
    N, L = patch_scores.shape
    h = int(math.isqrt(L))
    S = ev["map_size"]
    kernel = _gaussian(ev["gauss_kernel"], ev["gauss_sigma"], device)
    top = max(1, int(S * S * ev["image_top_ratio"]))
    maps, scores = [], []
    for s in range(0, N, batch):
        m = patch_scores[s:s + batch].to(device).float().reshape(-1, 1, h, h)
        m = F.interpolate(m, size=crop, mode="bilinear", align_corners=True)
        m = F.interpolate(m, size=S, mode="bilinear", align_corners=False)
        m = F.conv2d(m, kernel, padding=ev["gauss_kernel"] // 2)[:, 0]
        scores.append(m.flatten(1).topk(top, dim=1).values.mean(1).double().cpu())
        maps.append(m.half().cpu())
    return torch.cat(maps), torch.cat(scores).numpy()


# ----------------------------------------------------------------------------- image level
def threshold_at_recall(scores, labels, recall):
    """Largest threshold that still flags `recall` of the anomalous images."""
    pos = np.sort(scores[labels == 1])
    return pos[int(np.floor((1 - recall) * len(pos)))] if len(pos) else np.inf


def image_metrics(test_scores, labels, cal_scores, ev):
    """Threshold-free metrics on TEST + recall / FPR at the operating threshold fixed on CAL."""
    t = float(np.quantile(cal_scores, ev["cal_quantile"]))
    m = {"threshold_cal": t}
    if labels.min() != labels.max():
        fpr, tpr, _ = roc_curve(labels, test_scores)
        m["auroc"] = roc_auc_score(labels, test_scores)
        m["ap"] = average_precision_score(labels, test_scores)
        m["fpr95"] = float(fpr[np.searchsorted(tpr, ev["recall_for_fpr"])])
    flag = test_scores >= t
    m["recall_cal"] = float(flag[labels == 1].mean()) if (labels == 1).any() else np.nan
    m["fpr_cal"] = float(flag[labels == 0].mean()) if (labels == 0).any() else np.nan
    return m


def decision_changes(ref_scores, ref_t, new_scores, new_t, labels, prefix):
    """Images whose decision changes between the reference (Dinomaly) and a method.
    Two settings are reported:  r95_  thresholds chosen on TEST so that both reach 95 % recall
    (descriptive comparison at equal recall);  cal_  each method at its own CAL threshold (deployment)."""
    a, b = ref_scores >= ref_t, new_scores >= new_t
    ok, bad = labels == 0, labels == 1
    out = {"fa_ref": (a & ok).sum(), "fa_method": (b & ok).sum(), "fa_corrected": (a & ~b & ok).sum(),
           "fa_new": (~a & b & ok).sum(), "defects_recovered": (~a & b & bad).sum(),
           "defects_lost": (a & ~b & bad).sum()}
    return {f"{prefix}{k}": int(v) for k, v in out.items()}


# ----------------------------------------------------------------------------- pixel level
def label_regions(masks):
    """Connected defect regions, numbered globally (0 = background). Computed once per category."""
    regions = np.zeros(masks.shape, dtype=np.int32)
    n = 0
    for i, m in enumerate(masks):
        lab, k = ndimage.label(m, structure=np.ones((3, 3)))
        regions[i] = np.where(lab > 0, lab + n, 0)
        n += k
    return torch.from_numpy(regions), n


@torch.no_grad()
def pixel_metrics(maps, masks, regions, n_regions, ev, device="cuda", bins=16384, fpr_limit=0.3):
    """Pixel AUROC, AP and F1-max (histogram, exact up to the bin width) and AU-PRO up to FPR 0.3, in [0, 1].
    AP and F1-max are the precision-recall metrics reported by Dinomaly (they penalise false-positive pixels).
    AU-PRO thresholds are quantiles of the normal pixels, so the FPR axis is sampled evenly on [0, 0.3];
    the curve is closed with its two end points (nothing flagged; everything flagged) and integrated
    exactly up to FPR 0.3."""
    if n_regions == 0:
        return {}
    a = maps.to(device).float().flatten()
    gt = torch.from_numpy(masks).to(device).flatten()
    lo, hi = a.min(), a.max()
    q = ((a - lo) / (hi - lo + 1e-12) * (bins - 1)).long()
    pos = torch.bincount(q[gt], minlength=bins).double().flip(0).cumsum(0)
    neg = torch.bincount(q[~gt], minlength=bins).double().flip(0).cumsum(0)
    tpr = torch.cat([torch.zeros(1, device=device), pos / pos[-1]])
    fpr = torch.cat([torch.zeros(1, device=device), neg / neg[-1]])
    auroc = torch.trapz(tpr, fpr).item()
    prec = pos / (pos + neg).clamp_min(1)                            # threshold at each bin, from the top
    rec = pos / pos[-1]
    ap = (torch.diff(torch.cat([torch.zeros(1, device=device, dtype=rec.dtype), rec])) * prec).sum().item()
    f1max = (2 * prec * rec / (prec + rec).clamp_min(1e-12)).max().item()

    reg = regions.to(device).flatten()
    inside = reg > 0
    area = torch.bincount(reg[inside], minlength=n_regions + 1)[1:].double()
    normal = torch.sort(a[~gt], descending=True).values
    n_neg = len(normal)
    fp_axis, pro_axis = [0.0, 1.0], [0.0, 1.0]                  # end points of the curve
    for f in np.linspace(0, fpr_limit, ev["pro_thresholds"]):
        t = normal[min(int(f * n_neg), n_neg - 1)]
        on = a > t
        hit = torch.bincount(reg[inside & on], minlength=n_regions + 1)[1:].double()
        pro_axis.append((hit / area).mean().item())
        fp_axis.append(((on & ~gt).sum() / n_neg).item())
    fp, pro = np.array(fp_axis), np.array(pro_axis)
    o = np.lexsort((pro, fp))                                    # by FPR, then PRO (vertical steps)
    fp, pro = fp[o], pro[o]
    keep = fp <= fpr_limit
    fp_k = np.append(fp[keep], fpr_limit)
    pro_k = np.append(pro[keep], pro[np.searchsorted(fp, fpr_limit, side="right") - 1]
                      if fp[keep][-1] == fpr_limit else np.interp(fpr_limit, fp, pro))
    return {"pixel_auroc": auroc, "pixel_ap": ap, "pixel_f1max": f1max, "aupro": float(_trapz(pro_k, fp_k) / fpr_limit)}
