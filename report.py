"""Paper tables and figures from the saved results (no GPU, about one minute).

    python report.py                          # every category
    python report.py --exclude mvtec/carpet   # drop categories (state it in the paper)

Reads results/final/<detector>/<dataset>/*.json|npz (evaluate.py) and results/final/hardware_*.csv (bench.py).
Writes results/paper/:
  RESULTS.md        every table, with the key numbers written as sentences (read this first)
  tables.tex        the same tables in LaTeX (booktabs), ready to paste in the paper
  csv/              every table as CSV, plus the per-category appendix
  fig_curves.pdf    FPR against recall, scores divided by the CAL threshold (operating point at 1)
  fig_hist.pdf      Open-AD image scores before / after ReCover, with the CAL threshold (mechanism)
  fig_size.pdf      FPR and recall at the CAL threshold against the memory size (compression)
  fig_examples_<detector>_<dataset>.pdf   corrected false alarms, kept defect, lost defect

All values in % except counts. Means over categories (as in Dinomaly); counts are sums over categories.
Deployment = image threshold fixed on CAL (0.99-quantile of held-out normal images), no test label used.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

DATASETS = ["mvtec", "visa", "openad"]            # development datasets (main tables)
CONFIRM = ["btad", "mpdd"]                        # never used during development: settings unchanged
MAIN_RUNS = {"dinomaly", "rd4ad"}                 # other runs (dinomaly_seed2, ...) are training-seed repeats
NAMES = {"mvtec": "MVTec AD", "visa": "VisA", "openad": "Open-AD", "btad": "BTAD", "mpdd": "MPDD"}
DET = {"dinomaly": "Dinomaly", "rd4ad": "RD4AD"}
VIEW = {"dinomaly": (448, 392), "rd4ad": (293, 256)}   # resize, centre crop of each detector (as in data.py)
MAIN_ORDER = ["PatchCore", "RD4AD", "RD4AD + ReCover", "Dinomaly", "Dinomaly + ReCover"]
ABLATION = {                                     # family in evaluate.py -> (group, label in the paper)
    "ReCover (cover of F)": ("What to store", "F: worst-reconstructed 1 % (ReCover)"),
    "Coreset in TRAIN": ("What to store", "Coreset of TRAIN"),
    "Random in TRAIN": ("What to store", "Random patches of TRAIN"),
    "Cover of strict errors (R > tau)": ("Definition of F", "Strict errors only (R > tau)"),
    "All of F (no compression)": ("Compression of F", "All of F (no compression)"),
    "Top-R in F": ("Compression of F", "Highest errors in F"),
    "Coreset in F": ("Compression of F", "Coreset of F"),
    "Random in F": ("Compression of F", "Random subset of F"),
    "Coreset in TRAIN (own r)": ("Own radius", "Coreset of TRAIN, its own radius"),
    "Random in TRAIN (own r)": ("Own radius", "Random patches of TRAIN, their own radius"),
}
BOOTSTRAP = {"mvtec", "visa"}                    # datasets whose test images can be resampled independently
PCT = ["i_auroc", "i_ap", "i_f1max", "pixel_auroc", "pixel_ap", "pixel_f1max", "aupro", "fpr_cal", "recall_cal", "f1_cal", "influence_cal"]
LOWER = {"fpr_cal"}                              # lower is better
LABEL = {"i_auroc": "I-AUROC", "i_ap": "I-AP", "i_f1max": "I-F1max", "pixel_auroc": "P-AUROC", "pixel_ap": "P-AP", "pixel_f1max": "P-F1max", "aupro": "AU-PRO",
         "fpr_cal": "FPR", "recall_cal": "Recall", "f1_cal": "F1", "size": "Memory", "influence_cal": "Influence"}


# ============================================================================= loading
def f1max(labels, s):
    p, r, _ = precision_recall_curve(labels, s)
    return float(np.max(2 * p * r / np.maximum(p + r, 1e-12)))


def score_key(row, files):
    k = f"{row['method']}|{row.get('mode', '')}|{row.get('seed', '')}|{row.get('size', '')}"
    if k in files:
        return k
    head = k.rsplit("|", 1)[0]                   # sizes saved as 1071 or 1071.0
    alt = [f for f in files if f.rsplit("|", 1)[0] == head]
    return alt[0] if len(alt) == 1 else None


def load(root, exclude):
    rows, diags, store = [], [], {}
    for f in sorted(root.glob("*/*/*.json")):
        j = json.load(open(f))
        d = j["diagnostics"]
        if f"{d['dataset']}/{d['category']}" in exclude:
            continue
        z = np.load(f.with_suffix(".npz"))
        labels = z["labels"]
        run = f.parent.parent.name
        d["run"] = run
        for r in j["rows"]:
            r["run"] = run
            if "score sum" in r["method"]:      # older runs: score-sum fusion, not used in the paper
                continue
            r["family"] = r["method"].rsplit(" s", 1)[0] if r.get("seed", "") != "" else r["method"]
            k = score_key(r, z.files)
            if k is not None and labels.min() != labels.max():
                s, t = z[k], r["threshold_cal"]
                flag = s >= t
                tp, fp, npos = int(flag[labels == 1].sum()), int(flag[labels == 0].sum()), int((labels == 1).sum())
                r.update(i_auroc=roc_auc_score(labels, s), i_ap=average_precision_score(labels, s),
                         i_f1max=f1max(labels, s), n_fp_cal=fp, n_tp_cal=tp, n_normal=int((labels == 0).sum()),
                         n_anomalous=npos, f1_cal=2 * tp / max(tp + fp + npos, 1))
                if r["table"] == "main" and run in MAIN_RUNS:
                    store[(r["detector"], d["dataset"], d["category"], r["method"])] = (labels, s, t)
            rows.append(r)
        diags.append(d)
    df = pd.DataFrame(rows)
    return df, pd.DataFrame(diags), store


# ============================================================================= tables
def wide(df, index, cols, datasets, agg="mean", order=None):
    parts = []
    for ds in datasets:
        sub = df[df.dataset == ds]
        if len(sub):
            t = sub.groupby(index, sort=False)[[c for c in cols if c in sub]].agg(agg)
            t.columns = pd.MultiIndex.from_product([[NAMES[ds]], t.columns])
            parts.append(t)
    t = pd.concat(parts, axis=1) if parts else pd.DataFrame()
    if order is not None and len(t):
        t = t.reindex([o for o in order if o in t.index])
    return t


def fast_auc(pos, neg):
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([pos, neg]))
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def bootstrap(pairs, B=1000, seed=0):
    """Paired bootstrap over TEST images, stratified by label within each category; CAL thresholds fixed."""
    rng = np.random.default_rng(seed)
    out = np.zeros((B, 3))
    for b in range(B):
        dfp = dtp = nn = na = 0
        dauc = []
        for (lab, sb, tb), (_, sr, tr) in pairs:
            n, a = np.where(lab == 0)[0], np.where(lab == 1)[0]
            n, a = rng.choice(n, len(n)), rng.choice(a, len(a))
            dfp += int((sr[n] >= tr).sum()) - int((sb[n] >= tb).sum())
            dtp += int((sr[a] >= tr).sum()) - int((sb[a] >= tb).sum())
            nn, na = nn + len(n), na + len(a)
            dauc.append(fast_auc(sr[a], sr[n]) - fast_auc(sb[a], sb[n]))
        out[b] = dfp / nn, dtp / na, np.mean(dauc)
    return np.percentile(out, [2.5, 97.5], axis=0)


def matched_fpr(lab, s_ref, t_ref, s):
    """FPR of scores s at the recall the reference reaches at its CAL threshold (threshold set on TEST)."""
    target = (s_ref[lab == 1] >= t_ref).mean()
    pos = np.sort(s[lab == 1])
    t = pos[int(np.floor((1 - target) * len(pos)))] if len(pos) else np.inf
    return float((s[lab == 0] >= t).mean())


def gain_table(main, store, datasets=DATASETS):
    from scipy.stats import wilcoxon
    out = []
    for det in ["Dinomaly", "RD4AD"]:
        for ds in datasets:
            sub = main[(main.detector == det) & (main.dataset == ds)]
            b = sub[sub.method == det].set_index("category")
            r = sub[sub.method == f"{det} + ReCover"].set_index("category")
            cats = list(b.index.intersection(r.index))
            if not cats:
                continue
            pairs = [(store[(det, ds, c, det)], store[(det, ds, c, f"{det} + ReCover")]) for c in cats
                     if (det, ds, c, det) in store and (det, ds, c, f"{det} + ReCover") in store]
            N, P = b.loc[cats, "n_normal"].sum(), b.loc[cats, "n_anomalous"].sum()
            ch = np.zeros(4, int)                # false alarms corrected / new, defects recovered / lost
            mr0, mr1 = [], []
            for (lab, sb, tb), (_, sr, tr) in pairs:
                a_, b_ = sb >= tb, sr >= tr
                ch += [(a_ & ~b_ & (lab == 0)).sum(), (~a_ & b_ & (lab == 0)).sum(),
                       (~a_ & b_ & (lab == 1)).sum(), (a_ & ~b_ & (lab == 1)).sum()]
                mr0.append(matched_fpr(lab, sb, tb, sb))
                mr1.append(matched_fpr(lab, sb, tb, sr))
            fp0, fp1 = b.loc[cats, "n_fp_cal"].sum(), r.loc[cats, "n_fp_cal"].sum()
            tp0, tp1 = b.loc[cats, "n_tp_cal"].sum(), r.loc[cats, "n_tp_cal"].sum()
            row = {"detector": det, "dataset": NAMES[ds], "categories": len(cats),
                   "false alarms": f"{fp0} -> {fp1} / {N}", "corrected": ch[0], "new": ch[1],
                   "defects found": f"{tp0} -> {tp1} / {P}", "recovered": ch[2], "lost": ch[3],
                   "dFPR pooled": 100 * (fp1 - fp0) / N, "dRecall pooled": 100 * (tp1 - tp0) / P,
                   "FPR at detector recall (TEST labels)": f"{100 * np.mean(mr0):.1f} -> {100 * np.mean(mr1):.1f}",
                   "dAUROC": 100 * (r.loc[cats, "i_auroc"] - b.loc[cats, "i_auroc"]).mean()}
            if pairs and ds in BOOTSTRAP:        # Open-AD: successive test images are not independent -> counts only
                (l0, l1, l2), (h0, h1, h2) = 100 * bootstrap(pairs)
                row.update({"dFPR 95% CI": f"[{l0:+.1f}, {h0:+.1f}]", "dRecall 95% CI": f"[{l1:+.1f}, {h1:+.1f}]",
                            "dAUROC 95% CI": f"[{l2:+.2f}, {h2:+.2f}]"})
            for m, sign in [("i_auroc", 1), ("fpr_cal", -1), ("recall_cal", 1)]:
                dd = (r.loc[cats, m] - b.loc[cats, m]).dropna() * sign
                row[f"{LABEL[m]} W/T/L"] = f"{(dd > 0).sum()}/{(dd == 0).sum()}/{(dd < 0).sum()}"
                row[f"{LABEL[m]} p"] = wilcoxon(dd).pvalue if len(dd) >= 6 and (dd != 0).any() else np.nan
            out.append(row)
    return pd.DataFrame(out)


def seeds_table(df):
    """Same comparison repeated with independently trained detectors (training seeds)."""
    runs = sorted(r for r in set(df.run) if r.startswith("dinomaly"))
    seeded = [r for r in runs if r != "dinomaly"]
    if not seeded:
        return None
    main = df[(df.table == "main") & df.run.isin(runs)]
    out = []
    for ds in sorted(set(main[main.run.isin(seeded)].dataset), key=lambda x: (DATASETS + CONFIRM).index(x)):
        for run in runs:
            sub = main[(main.run == run) & (main.dataset == ds)]
            b, r = sub[sub.method == "Dinomaly"], sub[sub.method == "Dinomaly + ReCover"]
            if not len(b) or not len(r):
                continue
            out.append({"dataset": NAMES[ds], "seed": run.replace("dinomaly_", "") if run != "dinomaly" else "seed1",
                        "I-AUROC": f"{100 * b.i_auroc.mean():.1f} -> {100 * r.i_auroc.mean():.1f}",
                        "FPR": f"{100 * b.fpr_cal.mean():.1f} -> {100 * r.fpr_cal.mean():.1f}",
                        "Recall": f"{100 * b.recall_cal.mean():.1f} -> {100 * r.recall_cal.mean():.1f}",
                        "dAUROC": 100 * (r.i_auroc.mean() - b.i_auroc.mean()),
                        "dFPR": 100 * (r.fpr_cal.mean() - b.fpr_cal.mean()),
                        "dRecall": 100 * (r.recall_cal.mean() - b.recall_cal.mean())})
    t = pd.DataFrame(out)
    if not len(t):
        return None
    summ = t.groupby("dataset", sort=False)[["dAUROC", "dFPR", "dRecall"]].agg(["mean", "std", "count"])
    return t, summ


def fig_mechanism(root, out):
    """For corrected false alarms, a kept defect and a lost defect: the patch, the reference that the memory
    retrieved (a TRAIN patch) and the score change. Needs examples written by the current evaluate.py."""
    plt = setup_plt()
    from matplotlib.patches import Rectangle
    from PIL import Image
    files = []
    for ds_dir in sorted((root / "dinomaly").glob("*")) if (root / "dinomaly").exists() else []:
        cases = {"normal": [], "kept": [], "lost": []}
        for f in sorted(ds_dir.glob("*_examples.npz")):
            z = np.load(f, allow_pickle=True)
            if "ref_path" not in z.files:
                continue
            tb, tr = float(z["thr_base"]), float(z["thr_recover"])
            for i in range(len(z["labels"])):
                mb, mr = z["base"][i].astype(np.float32), z["recover"][i].astype(np.float32)
                top = max(1, int(0.01 * mb.size))
                sb, sr = np.sort(mb.ravel())[-top:].mean(), np.sort(mr.ravel())[-top:].mean()
                kind = "normal" if z["labels"][i] == 0 else ("kept" if sr >= tr else "lost")
                cases[kind].append(dict(path=str(z["paths"][i]), ref=str(z["ref_path"][i]), p=int(z["patch"][i]),
                                        q=int(z["ref_patch"][i]), R=float(z["patch_R"][i]), s=float(z["patch_s"][i]),
                                        d=float(z["patch_d"][i]), g=int(z["grid"]), cr=int(z["crop"]),
                                        rs=int(z["resize"]), r=float(z["r"]), Sb=sb / tb, Sr=sr / tr))
        ex = [("normal, false alarm removed", c) for c in cases["normal"][:2]] + \
             [("defect, still detected", c) for c in cases["kept"][:1]] + \
             [("defect, missed with ReCover", c) for c in cases["lost"][:1]]
        if not ex:
            continue
        fig, axes = plt.subplots(len(ex), 4, figsize=(7.2, 1.9 * len(ex)), squeeze=False)
        view = lambda path, rs, cr: Image.open(path).convert("RGB").resize((rs, rs)).crop(
            ((rs - cr) // 2, (rs - cr) // 2, (rs - cr) // 2 + cr, (rs - cr) // 2 + cr))
        for row, (title, c) in zip(axes, ex):
            ps = c["cr"] / c["g"]
            for k, (path, idx, color, lab) in enumerate([(c["path"], c["p"], "red", "test image"),
                                                        (c["ref"], c["q"], "lime", "nearest reference (TRAIN)")]):
                try:
                    im = view(path, c["rs"], c["cr"])
                except (OSError, ValueError):
                    im = Image.new("RGB", (c["cr"], c["cr"]))
                y, x = (idx // c["g"]) * ps, (idx % c["g"]) * ps
                ax = row[2 * k]
                ax.imshow(im)
                ax.add_patch(Rectangle((x, y), ps, ps, fill=False, ec=color, lw=1.5))
                ax.set_title(f"{title}" if k == 0 else lab, fontsize=7)
                w = 3 * ps                                               # context: 7 x 7 patches around it
                box = (max(0, x - w), max(0, y - w), min(c["cr"], x + ps + w), min(c["cr"], y + ps + w))
                zx = row[2 * k + 1]
                zx.imshow(im.crop(tuple(int(v) for v in box)))
                zx.add_patch(Rectangle((x - box[0], y - box[1]), ps, ps, fill=False, ec=color, lw=1.5))
                if k == 0:
                    zx.set_title(f"patch: R={c['R']:.3f} -> s={c['s']:.3f}", fontsize=7)
                else:
                    zx.set_title(f"distance d={c['d']:.3f} (r={c['r']:.3f})", fontsize=7)
            row[0].set_xlabel(f"image score / threshold: {c['Sb']:.2f} -> {c['Sr']:.2f}", fontsize=7)
            for ax in row:
                ax.set_xticks([])
                ax.set_yticks([])
        fig.tight_layout()
        f = out / f"fig_mechanism_{ds_dir.name}.pdf"
        fig.savefig(f)
        fig.savefig(f.with_suffix(".png"), dpi=200)
        plt.close(fig)
        files.append(f.name)
    return files


# ============================================================================= LaTeX
def fmt(v, col):
    if pd.isna(v):
        return "--"
    if col in PCT:
        return f"{100 * v:.1f}"
    if col in ("size", "memory_patches", "n_F", "memory_recover"):
        if v == 0:
            return "--"
        return f"{v:,.0f}".replace(",", "\\,")
    if isinstance(v, (int, np.integer)) or float(v).is_integer():
        return f"{v:.0f}"
    return f"{v:.2f}"


def latex(t, caption, label, bold=True, star=True):
    if t is None or not len(t):
        return ""
    cols = list(t.columns)
    groups = [(g, [c for c in cols if c[0] == g]) for g in dict.fromkeys(c[0] for c in cols)]
    best = {}
    if bold:
        for c in cols:
            if c[1] in PCT and c[1] != "influence_cal" and t[c].notna().sum() > 1:
                best[c] = t[c].min() if c[1] in LOWER else t[c].max()
    env = "table*" if star else "table"
    s = [f"\\begin{{{env}}}[t]", "\\centering\\small", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
         "\\setlength{\\tabcolsep}{4pt}", "\\resizebox{\\linewidth}{!}{%" if len(cols) >= 10 else "{%",
         f"\\begin{{tabular}}{{l{'c' * len(cols)}}}", "\\toprule",
         " & " + " & ".join(f"\\multicolumn{{{len(cs)}}}{{c}}{{{g}}}" for g, cs in groups) + " \\\\"]
    pos = 2
    rules = []
    for g, cs in groups:
        rules.append(f"\\cmidrule(lr){{{pos}-{pos + len(cs) - 1}}}")
        pos += len(cs)
    s.append(" ".join(rules))
    arrow = lambda m: (" $\\downarrow$" if m in LOWER else " $\\uparrow$") if m in PCT else ""
    s.append("Method & " + " & ".join(LABEL.get(c[1], c[1]) + arrow(c[1]) for c in cols) + " \\\\")
    s.append("\\midrule")
    for idx, row in t.iterrows():
        name = idx if isinstance(idx, str) else " / ".join(map(str, idx))
        cells = []
        for c in cols:
            v = fmt(row[c], c[1])
            if c in best and pd.notna(row[c]) and np.isclose(row[c], best[c]):
                v = f"\\textbf{{{v}}}"
            cells.append(v)
        bolded = name.endswith("ReCover") or name.startswith("F:")
        s.append((f"\\textbf{{{name}}}" if bolded else name).replace("%", "\\%").replace(">", "$>$") + " & "
                 + " & ".join(cells) + " \\\\")
    s += ["\\bottomrule", "\\end{tabular}}", f"\\end{{{env}}}", ""]
    return "\n".join(s)


def ci(row, col):
    v = row.get(col, "")
    return v if isinstance(v, str) else ""


def latex_gains(g):
    """Compact table: what changes in the decisions when ReCover is added (CAL thresholds, pooled counts)."""
    if g is None or not len(g):
        return ""
    s = ["\\begin{table*}[t]", "\\centering\\small",
         "\\caption{Decisions at the CAL threshold, detector alone $\\rightarrow$ with ReCover (counts summed over "
         "categories). Corrected/new: false alarms removed/added; recovered/lost: defects gained/missed. "
         "95\\,\\% intervals (MVTec AD, VisA): paired bootstrap over test images, models and thresholds fixed; "
         "Open-AD: exact counts only, as its test images are not independent.}", "\\label{tab:gains}",
         "\\setlength{\\tabcolsep}{4pt}", "\\begin{tabular}{llcccccccc}", "\\toprule",
         "Detector & Dataset & False alarms & corr. & new & Defects found & recov. & lost & "
         "$\\Delta$FPR (pts) & $\\Delta$Recall (pts) \\\\", "\\midrule"]
    for _, r in g.iterrows():
        fa = r["false alarms"].replace(" -> ", " $\\rightarrow$ ")
        df_ = r["defects found"].replace(" -> ", " $\\rightarrow$ ")
        s.append(f"{r.detector} & {r.dataset} & {fa} & {r.corrected} & {r.new} & {df_} & {r.recovered} & {r.lost} & "
                 f"{r['dFPR pooled']:+.1f} {ci(r, 'dFPR 95% CI')} & {r['dRecall pooled']:+.1f} "
                 f"{ci(r, 'dRecall 95% CI')} \\\\")
    s += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
    return "\n".join(s)


def latex_hw(t, mem):
    if t is None or not len(t):
        return ""
    t = t.reset_index()
    t = t[t.device == t.device.iloc[0]]
    build = ""
    if mem is not None and ("Dinomaly", "openad") in mem.index:
        b = mem.loc[("Dinomaly", "openad")]
        build = f" Building the ReCover memory takes {b.build_recover_s:.1f}\\,s (Open-AD, features already extracted)."
    s = ["\\begin{table}[t]", "\\centering\\small",
         f"\\caption{{Inference cost, one image at a time (Open-AD, {t.precision.iloc[0]}, {t.device.iloc[0]}).{build}}}",
         "\\label{tab:cost}", "\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{lcccccc}", "\\toprule",
         "Method & Latency (ms) & P95 (ms) & Images/s & Peak GPU (MB) & Memory (MB) & Energy (J/img) \\\\",
         "\\midrule"]
    order = {m: i for i, m in enumerate(MAIN_ORDER)}
    for _, r in t.sort_values("method", key=lambda c: c.map(order).fillna(99)).iterrows():
        mem_mb = f"{r.memory_mb_fp32:.1f}" if r.get("memory_mb_fp32", 0) else "--"
        en = f"{r.energy_j_per_image:.2f}" if pd.notna(r.get("energy_j_per_image")) else "--"
        name = f"\\textbf{{{r.method}}}" if r.method.endswith("ReCover") else r.method
        s.append(f"{name} & {r.latency_median_ms:.1f} & {r.latency_p95_ms:.1f} & {r.images_per_s:.1f} & "
                 f"{r.peak_gpu_mb:.0f} & {mem_mb} & {en} \\\\")
    s += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(s)


# ============================================================================= figures
def setup_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "pdf.fonttype": 42})
    return plt


def fig_curves(store, out):
    """FPR against recall with scores divided by each category's CAL threshold, pooled over categories.
    The dot is the deployed operating point (normalised score = 1)."""
    plt = setup_plt()
    dets = [d for d in ["Dinomaly", "RD4AD"] if any(k[0] == d for k in store)]
    dss = [d for d in DATASETS + CONFIRM if any(k[1] == d for k in store)]
    if not dets or not dss:
        return None
    fig, axes = plt.subplots(len(dets), len(dss), figsize=(2.4 * len(dss), 2.2 * len(dets)), squeeze=False)
    for i, det in enumerate(dets):
        for j, ds in enumerate(dss):
            ax = axes[i, j]
            for meth, color in [(det, "0.45"), (f"{det} + ReCover", "tab:red")]:
                parts = [v for k, v in store.items() if k[0] == det and k[1] == ds and k[3] == meth]
                if not parts:
                    continue
                lab = np.concatenate([p[0] for p in parts])
                s = np.concatenate([p[1] / p[2] for p in parts])
                fpr, tpr, thr = roc_curve(lab, s)
                ax.plot(100 * fpr, 100 * tpr, color=color, lw=1.6 if "ReCover" in meth else 1.2,
                        label=meth.replace(det, "detector") if i == 0 and j == 0 else None)
                f0, r0 = (s[lab == 0] >= 1).mean(), (s[lab == 1] >= 1).mean()
                ax.plot(100 * f0, 100 * r0, "o", color=color, ms=5, mec="white", mew=0.8)
            ax.set_xlim(0, 30 if ds != "openad" else 60)
            ax.set_title(f"{det} - {NAMES[ds]}", fontsize=8)
            ax.set_xlabel("FPR (%)")
            if j == 0:
                ax.set_ylabel("Recall (%)")
            ax.grid(alpha=0.25)
    axes[0, 0].legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    f = out / "fig_curves.pdf"
    fig.savefig(f)
    fig.savefig(f.with_suffix(".png"), dpi=200)
    plt.close(fig)
    return f.name


def fig_hist(store, out, ds="openad"):
    plt = setup_plt()
    keys = [k for k in store if k[1] == ds and k[0] == "Dinomaly"]
    if not keys:
        return None
    cat = keys[0][2]
    b, r = store.get(("Dinomaly", ds, cat, "Dinomaly")), store.get(("Dinomaly", ds, cat, "Dinomaly + ReCover"))
    if b is None or r is None:
        return None
    hi = max(np.percentile(b[1] / b[2], 99), np.percentile(r[1] / r[2], 99), 1.6)
    bins = np.linspace(0, hi, 40)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.2), sharey=True)
    for ax, (lab, s, t), title in zip(axes, [b, r], ["Dinomaly", "Dinomaly + ReCover"]):
        s = s / t
        ax.hist(s[lab == 0], bins, alpha=0.65, color="tab:blue",
                label=f"normal: {int((s[lab == 0] >= 1).sum())} false alarms")
        ax.hist(s[lab == 1], bins, alpha=0.55, color="tab:red",
                label=f"defect: {int((s[lab == 1] >= 1).sum())} detected")
        ax.axvline(1, color="k", ls="--", lw=1)
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("image score / CAL threshold")
        ax.legend(fontsize=7, loc="best")
    axes[0].set_ylabel("test images")
    fig.suptitle("Open-AD: image scores relative to each method's calibrated (CAL) threshold", fontsize=8)
    fig.tight_layout()
    f = out / "fig_hist.pdf"
    fig.savefig(f)
    fig.savefig(f.with_suffix(".png"), dpi=200)
    plt.close(fig)
    return f.name


def fig_size(df, diags, out):
    """FPR and recall at the CAL threshold against the memory size (% of |F|), for selections inside F."""
    plt = setup_plt()
    fams = {"ReCover (cover of F)": ("greedy cover (ReCover)", "tab:red", "o-"),
            "Top-R in F": ("highest errors in F", "tab:orange", "s--"),
            "Random in F": ("random subset of F", "0.5", "^:")}
    d = df[(df.detector == "Dinomaly") & df.table.isin(["size", "ablation"])
           & df.family.isin(list(fams) + ["All of F (no compression)"])]
    if not len(d) or not len(diags):
        return None
    nF = diags.set_index(["detector", "dataset", "category"])["n_F"]
    d = d.assign(pct=[100 * r["size"] / nF.get((r["detector"], r["dataset"], r["category"]), np.nan)
                      for _, r in d.iterrows()],
                 frac=d["frac"].fillna(1.0) if "frac" in d else 1.0)
    base = df[(df.table == "main") & (df.method == "Dinomaly")]
    dss = [x for x in DATASETS if x in set(d.dataset)]
    fig, axes = plt.subplots(2, len(dss), figsize=(2.5 * len(dss), 3.9), squeeze=False, sharex=True)
    for j, ds in enumerate(dss):
        for i, (m, lab) in enumerate([("fpr_cal", "FPR at CAL threshold (%)"), ("recall_cal", "Recall at CAL threshold (%)")]):
            ax = axes[i, j]
            for fam, (name, color, style) in fams.items():
                g = d[(d.dataset == ds) & (d.family == fam)].groupby("frac")[["pct", m]].mean()
                ax.plot(g.pct, 100 * g[m], style, color=color, ms=3.5, lw=1.4, label=name)
            full = d[(d.dataset == ds) & (d.family == "All of F (no compression)")]
            if len(full):
                ax.plot(100, 100 * full[m].mean(), "*", color="k", ms=8, label="all of F")
            ax.axhline(100 * base[base.dataset == ds][m].mean(), color="k", ls="--", lw=0.9, label="detector alone")
            ax.set_xscale("log")
            ax.set_xticks([5, 10, 25, 50, 100], ["5", "10", "25", "50", "100"])
            ax.grid(alpha=0.25)
            if j == 0:
                ax.set_ylabel(lab)
            if i == 0:
                ax.set_title(NAMES[ds], fontsize=8)
            else:
                ax.set_xlabel("memory size (% of |F|)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    f = out / "fig_size.pdf"
    fig.savefig(f)
    fig.savefig(f.with_suffix(".png"), dpi=200)
    plt.close(fig)
    return f.name


def fig_examples(root, out, exclude, n_normal=3):
    plt = setup_plt()
    from PIL import Image
    files = []
    for det_dir in sorted(p for p in root.iterdir() if p.is_dir() and p.name in MAIN_RUNS):
        for ds_dir in sorted(p for p in det_dir.iterdir() if p.is_dir()):
            norm, kept, lost = [], [], []
            for f in sorted(ds_dir.glob("*_examples.npz")):
                if f"{ds_dir.name}/{f.name[:-len('_examples.npz')]}" in exclude:
                    continue
                z = np.load(f, allow_pickle=True)
                tb, tr = float(z["thr_base"]), float(z["thr_recover"])
                for i in range(len(z["labels"])):
                    mb, mr = z["base"][i].astype(np.float32), z["recover"][i].astype(np.float32)
                    top = max(1, int(0.01 * mb.size))
                    sb, sr = np.sort(mb.ravel())[-top:].mean(), np.sort(mr.ravel())[-top:].mean()
                    e = (str(z["paths"][i]), mb, mr, tb, tr, sb, sr, z["masks"][i] if "masks" in z.files else None)
                    if z["labels"][i] == 0:
                        norm.append(e)
                    elif sb >= tb and sr < tr:
                        lost.append(e)
                    elif sr >= tr:
                        kept.append(e)
            ex = [("normal", e) for e in norm[:n_normal]] + [("defect", e) for e in kept[:1]] + \
                 [("defect, missed with ReCover", e) for e in lost[:1]]
            if not ex:
                continue
            name = DET.get(det_dir.name, det_dir.name)
            fig, axes = plt.subplots(len(ex), 3, figsize=(5.4, 1.85 * len(ex)), squeeze=False)
            for row, (kind, (path, mb, mr, tb, tr, sb, sr, mask)) in zip(axes, ex):
                try:
                    rs, cr = VIEW.get(det_dir.name, (448, 392))
                    o = (rs - cr) // 2
                    img = Image.open(path).convert("RGB").resize((rs, rs)).crop((o, o, o + cr, o + cr))
                    img = np.asarray(img.resize(mb.shape[::-1]))
                except (OSError, ValueError):
                    img = np.zeros((*mb.shape, 3), np.uint8)
                row[0].imshow(img)
                if mask is not None and np.asarray(mask).any():
                    row[0].contour(np.asarray(mask, dtype=float), levels=[0.5], colors="lime", linewidths=0.8)
                row[0].set_title(kind, fontsize=7)
                for ax, m, t, s, title in [(row[1], mb, tb, sb, name), (row[2], mr, tr, sr, f"{name} + ReCover")]:
                    ax.imshow(img)
                    ax.imshow(np.clip(m / t, 0, 2), cmap="jet", vmin=0, vmax=2, alpha=0.45)
                    ax.set_title(f"{title}: {'ALARM' if s >= t else 'no alarm'} ({s / t:.2f})", fontsize=7)
                for ax in row:
                    ax.axis("off")
            fig.tight_layout()
            f = out / f"fig_examples_{det_dir.name}_{ds_dir.name}.pdf"
            fig.savefig(f)
            fig.savefig(f.with_suffix(".png"), dpi=200)
            plt.close(fig)
            files.append(f.name)
    return files


# ============================================================================= main
def md(t, digits=1):
    if t is None or not len(t):
        return "_not available_\n"
    t = t.copy()
    for c in t.columns:
        m = c[1] if isinstance(c, tuple) else c
        if m in PCT:
            t[c] = 100 * t[c]
    t.columns = [" ".join(map(str, c)) if isinstance(c, tuple) else c for c in t.columns]
    return t.round(digits).to_markdown() + "\n"


def sentences(gains):
    out = []
    for _, g in gains.iterrows():
        out.append(f"- **{g.detector}, {g.dataset}** ({g.categories} categories): false alarms {g['false alarms']} "
                   f"({g.corrected} corrected, {g.new} new); defects found {g['defects found']} "
                   f"({g.recovered} recovered, {g.lost} lost); pooled FPR {g['dFPR pooled']:+.1f} pts "
                   f"{ci(g, 'dFPR 95% CI')}, pooled recall {g['dRecall pooled']:+.1f} pts "
                   f"{ci(g, 'dRecall 95% CI')}, I-AUROC {g.dAUROC:+.2f} pts.")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", help="raw results folder (default: results/final from config.yaml)")
    ap.add_argument("--out", help="output folder (default: results/paper)")
    ap.add_argument("--exclude", nargs="*", default=[], help="dataset/category to drop, e.g. mvtec/carpet")
    a = ap.parse_args()
    if a.root:
        root = Path(a.root)
        out = Path(a.out) if a.out else root.parent / "paper"
    else:
        from data import load_config
        cfg = load_config()
        root, out = cfg["results"] / "final", Path(a.out) if a.out else cfg["results"] / "paper"
    exclude = set(a.exclude)
    (out / "csv").mkdir(parents=True, exist_ok=True)
    df, diags, store = load(root, exclude)
    if not len(df):
        raise SystemExit(f"no result under {root}: run evaluate.py first")
    all_df = df
    df = df[df.run.isin(MAIN_RUNS)]
    diags = diags[diags.run.isin(MAIN_RUNS)] if len(diags) else diags
    ds_ = [d for d in DATASETS if d in set(df.dataset)]
    dc_ = [d for d in CONFIRM if d in set(df.dataset)]
    main_df = df[df.table == "main"]
    STD = ["i_auroc", "i_ap", "i_f1max", "pixel_auroc", "pixel_ap", "pixel_f1max", "aupro"]

    t_std = wide(main_df, "method", STD, ds_, order=MAIN_ORDER)
    t_std = t_std.dropna(axis=1, how="all")
    t_dep = wide(main_df, "method", ["fpr_cal", "recall_cal", "f1_cal"], ds_, order=MAIN_ORDER)
    t_cnt = wide(main_df, "method", ["n_fp_cal", "n_normal", "n_tp_cal", "n_anomalous"], ds_, agg="sum",
                 order=MAIN_ORDER)
    gains = gain_table(main_df, store)
    t_conf = wide(main_df, "method", ["i_auroc", "pixel_ap", "aupro", "fpr_cal", "recall_cal"], dc_, order=MAIN_ORDER)
    t_conf = t_conf.dropna(axis=1, how="all") if len(t_conf) else None
    gains_conf = gain_table(main_df, store, dc_) if dc_ else pd.DataFrame()
    seeds = seeds_table(all_df)

    abl = df[df.table.isin(["ablation", "radius"]) & df.family.isin(ABLATION)].copy()
    t_abl = None
    if len(abl):
        abl["variant"] = abl.family.map(lambda f: ABLATION[f][1])
        ref = main_df[main_df.method == "Dinomaly"].assign(variant="Dinomaly alone")
        order = ["Dinomaly alone"] + [v[1] for v in ABLATION.values()]
        t_abl = wide(pd.concat([ref, abl[abl.detector == "Dinomaly"]]), "variant",
                     ["fpr_cal", "recall_cal", "i_auroc", "size", "influence_cal"], ds_, order=order)
    sens = pd.concat([abl[(abl.family == "ReCover (cover of F)") & (abl.detector == "Dinomaly") & (abl.table == "ablation")]
                      .assign(setting="default: F = top 1 %, r at 10 %"),
                      df[(df.table == "sensitivity") & (df.detector == "Dinomaly")].assign(
                          setting=lambda d: d.method.str.replace("ReCover ", "")
                          .str.replace("f_q=0.98", "F = top 2 %").str.replace("f_q=0.995", "F = top 0.5 %")
                          .str.replace("r_q=0.05", "r at 5 %").str.replace("r_q=0.2", "r at 20 %"))])
    t_sens = wide(sens, "setting", ["fpr_cal", "recall_cal", "size"], ds_) if len(sens) else None

    t_hw = None
    hw = [pd.read_csv(f) for f in sorted(root.glob("hardware_*.csv"))]
    if hw:
        t_hw = pd.concat(hw)
        t_hw = t_hw[~t_hw.method.str.contains("score sum|coreset", case=False)].drop_duplicates(["device", "method", "precision"])
        cols = [c for c in ["device", "method", "precision", "latency_median_ms", "latency_p95_ms", "images_per_s",
                            "encoder_ms", "decoder_ms", "search_ms", "peak_gpu_mb", "weights_mb", "memory_patches",
                            "memory_mb_fp32", "power_w", "energy_j_per_image", "power_source"] if c in t_hw]
        t_hw = t_hw[cols].set_index(["device", "method"])
    t_mem = None
    if len(diags):
        t_mem = diags.groupby(["detector", "dataset"])[["tau", "r", "n_F", "memory_recover", "memory_mb_fp16",
                                                       "build_recover_s", "build_coreset_s"]].mean()
    per_cat = main_df.pivot_table(index=["dataset", "category"], columns="method",
                                  values=["i_auroc", "fpr_cal", "recall_cal"]) * 100

    figs = [fig_curves(store, out), fig_hist(store, out), fig_size(df, diags, out)] + fig_examples(root, out, exclude) \
        + fig_mechanism(root, out)
    figs = [f for f in figs if f]

    for name, t in [("1_standard", t_std), ("2_deployment", t_dep), ("2_counts", t_cnt), ("3_gains", gains),
                    ("4_ablation", t_abl), ("5_sensitivity", t_sens), ("6_hardware", t_hw), ("7_memory", t_mem),
                    ("8_per_category", per_cat), ("9_confirmation", t_conf), ("9_confirmation_gains", gains_conf),
                    ("10_seeds", seeds[0] if seeds else None), ("10_seeds_summary", seeds[1] if seeds else None)]:
        if t is not None and len(t):
            t.to_csv(out / "csv" / f"{name}.csv")

    tex = ["% Generated by report.py. Needs \\usepackage{booktabs,graphicx}. Values in %.", "",
           latex(t_std, "Standard metrics (mean over categories, \\%).", "tab:standard"),
           latex(t_dep, "Deployment: image threshold fixed on held-out normal images (CAL), no test label used "
                        "(mean over categories, \\%).", "tab:deploy"),
           latex_gains(gains),
           latex(t_abl, "Ablation (Dinomaly). Same radius $r$ and same corrected score; same memory size as "
                        "ReCover except \\emph{All of F} and \\emph{Strict errors}. Influence: share of CAL patches "
                        "within $r$ of the memory.", "tab:ablation"),
           latex(t_sens, "Sensitivity of ReCover (Dinomaly) to its two settings.", "tab:sensitivity", star=False),
           latex(t_conf, "Datasets not used during development (settings unchanged), Dinomaly (\\%).", "tab:confirm")
           if t_conf is not None else "",
           latex_hw(t_hw, t_mem)]
    (out / "tables.tex").write_text("\n".join(tex))

    text = ["# ReCover: final results", "",
            f"Excluded categories: {', '.join(sorted(exclude)) or 'none'}. Values in %, means over categories; "
            "counts are sums. Deployment = threshold fixed on CAL (no test label).", "",
            "## Key numbers (ReCover against the detector alone, at the deployed threshold)", *sentences(gains),
            *sentences(gains_conf), "",
            "## Table 1. Standard metrics", md(t_std),
            "## Table 2. Deployment (CAL threshold)", md(t_dep),
            "### Images", md(t_cnt, 0),
            "## Table 3. Decisions at the CAL threshold: counts summed over categories, pooled differences, 95 % paired "
            "bootstrap over test images for MVTec AD and VisA only (models and thresholds fixed; Open-AD: exact counts), Wilcoxon over categories (W/T/L = wins/ties/losses). "
            "The column 'FPR at detector recall' sets the threshold on TEST (descriptive only).",
            gains.round(4).to_markdown(index=False) + "\n" if len(gains) else "_not available_\n",
            "## Table 4. Ablation (Dinomaly)", md(t_abl),
            "## Table 5. Sensitivity (Dinomaly)", md(t_sens),
            "## Table 6. Hardware", t_hw.round(2).to_markdown() + "\n" if t_hw is not None else "_not available_\n",
            "## Table 8. Datasets not used during development (settings unchanged)", md(t_conf),
            gains_conf.round(4).to_markdown(index=False) + "\n" if len(gains_conf) else "",
            "## Table 9. Training seeds: same comparison with independently trained detectors",
            seeds[0].round(2).to_markdown(index=False) + "\n\n" + seeds[1].round(2).to_markdown() + "\n"
            if seeds else "_not available_\n",
            "## Table 7. Memory construction", t_mem.round(4).to_markdown() + "\n" if t_mem is not None else "",
            "## Appendix. Per category", per_cat.round(1).to_markdown() + "\n",
            "## Figures", *[f"- {f}" for f in figs], ""]
    (out / "RESULTS.md").write_text("\n".join(text))
    print("\n".join(text[:6 + len(gains)]))
    print(f"\nwritten: {out}/RESULTS.md, tables.tex, csv/ and {len(figs)} figures")


if __name__ == "__main__":
    main()
