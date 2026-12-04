"""Evaluation of ReCover with one frozen detector on one dataset (every table of the paper).

    python evaluate.py --detector dinomaly --dataset mvtec            # main table + ablation + sensitivity
    python evaluate.py --detector rd4ad --dataset visa                # main table only
    python evaluate.py --detector dinomaly --dataset mvtec --category carpet --force   # recompute one category
    python evaluate.py --detector dinomaly --dataset visa --parts main --force          # recompute the main table only
    python evaluate.py --detector dinomaly --dataset visa --model-name visa_seed2 --tag seed2 --parts main
                                                                     # another training seed (results in dinomaly_seed2/)

Protocol (frozen for the final evaluation, identical for every detector)
  TRAIN : the detector was trained on it; the ReCover memory is built from it
  CAL   : held-out normal images (splits "cal" + "design"): tau, r and every image threshold
  TEST  : official test set, evaluation only

Rows (column "table" of the outputs)
  main        detector alone | detector + ReCover | PatchCore (dinomaly runs only)
  ablation    same size m as ReCover, same radius r, same corrected score min(R, tau d / r):
              F greedy cover (ReCover), all of F, highest errors in F, coreset of F, random in F (3 seeds),
              coreset of TRAIN, random in TRAIN (3 seeds), greedy cover of the strict errors R > tau
  size        prefixes of the selections in F at 5, 10, 25, 50 % of m
  sensitivity r_q in {0.05, 0.20}, f_q in {0.98, 0.995}
  radius      coreset and random memories of TRAIN, each with its own radius (same rule: 10 % of CAL patches)

--parts chooses the tables to (re)compute; the rows of the other tables already saved are kept.

Outputs (never overwritten unless --force)
  results/final/<detector>/<dataset>/<category>.json          metrics of every row + diagnostics
  results/final/<detector>/<dataset>/<category>.npz           image scores of every row (report.py reads them)
  results/final/<detector>/<dataset>/<category>_examples.npz  maps for the qualitative figure
  work/final_memories/<detector>/<dataset>/<category>.pt      memory, tau, r, thresholds (bench.py reads them)
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

from data import categories, get_split, image_transform, load_config, loader
from detectors import get_detector
from metrics import postprocess
from evaluator import Evaluator
from recover_core import DEFAULTS, calibrate, capped, cover, kcenter, nearest, qt

SENSITIVITY = {"r_q": [0.05, 0.20], "f_q": [0.98, 0.995]}
FRACTIONS = [0.05, 0.10, 0.25, 0.50]
CORESET = 0.01                                   # PatchCore memory and k-center pool (1 % of TRAIN)
SEEDS = [0, 1, 2]
ALL_PARTS = ["main", "ablation", "size", "sensitivity", "radius"]


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.time()


def run_category(cfg, det, ds, cat, args, dev, out_dir, mem_dir):
    t_start = time.time()
    parts = set(args.parts)
    split = get_split(cfg, ds, cat)
    paths = lambda k: [t["path"] if isinstance(t, dict) else t for t in split[k]]
    det.load(ds, cat, model_name=args.model_name)
    Ztr, Rtr = det.extract(paths("train"))
    Zca, Rca = det.extract(paths("cal") + paths("design"))
    Zte, Rte = det.extract(paths("test"))
    L, D = Ztr.shape[1:]
    Zp, Rp = Ztr.reshape(-1, D), Rtr.flatten()
    Zc, Zt = Zca.reshape(-1, D), Zte.reshape(-1, D)
    del Ztr, Zca, Zte
    masks = any(t.get("mask") for t in split["test"])
    ev = Evaluator(cfg, ds, cat, split["test"], dev, resize=getattr(det, "resize", 448), crop=det.crop)
    s = {k: getattr(args, k) for k in DEFAULTS}

    def dist(ix):
        M = Zp[ix]
        return nearest(Zt, M, "cos", dev).reshape(-1, L), nearest(Zc, M, "cos", dev).reshape(-1, L)

    def add(table, method, st, sc, pixel=False, crop=det.crop, keep=False, **info):
        return ev(method, st, sc, crop=crop, pixel=pixel and masks, keep_maps=keep, mode=table, table=table,
                  detector=det.name, **info)

    def add_capped(table, method, ix, cal, pixel=False, **info):
        if len(ix) == 0:
            return add(table, method, Rte, Rca, pixel, size=0, **info)
        dt, dc = dist(ix)
        return add(table, method, capped(Rte, dt, cal["tau"], cal["r"]), capped(Rca, dc, cal["tau"], cal["r"]), pixel,
                   size=len(ix), influence_cal=float((dc <= cal["r"]).float().mean()), **info)

    sub = torch.randperm(len(Zc), generator=torch.Generator().manual_seed(0))[:200_000]   # as in calibrate

    def own_radius(ix):
        return max(qt(nearest(Zc[sub], Zp[ix], "cos", dev), s["r_q"]), 1e-6)

    # ---- the memory (always: every table needs it) -----------------------------------------------------
    add("main", det.name, Rte, Rca, pixel=True, size=0)          # reference row (detector alone), always first
    t0 = sync()
    cal = calibrate(Zp, Rp, Zc, Rca, dev, **s)
    M = cover(Zp, cal["F"], cal["r"], dev, cfg["recover"]["max_links"])
    build_recover = sync() - t0
    m = len(M)
    add_capped("main", f"{det.name} + ReCover", M, cal, pixel=True, **s)
    m_core = max(1, round(CORESET * len(Zp)))
    t0 = sync()
    core = kcenter(Zp, m_core, device=dev)
    build_core = sync() - t0

    # ---- main table: PatchCore -------------------------------------------------------------------------
    bank = None
    if "main" in parts and args.patchcore:
        from networks import WideResNetPatches
        wrn, tf = WideResNetPatches().to(dev).eval(), image_transform(256, 224)
        feats = lambda p: torch.cat([wrn(x.to(dev)).half().cpu() for x in loader(cfg, p, tf)])
        Wtr = feats(paths("train"))
        Lw, Dw = Wtr.shape[1:]
        Wp = Wtr.reshape(-1, Dw)
        del Wtr
        bank = Wp[kcenter(Wp, max(1, round(CORESET * len(Wp))), device=dev)]
        del Wp
        pc = lambda p: nearest(feats(p).reshape(-1, Dw), bank, "l2", dev).reshape(-1, Lw)
        add("main", "PatchCore", pc(paths("test")), pc(paths("cal") + paths("design")), pixel=True, crop=224,
            size=len(bank))
        del wrn

    # ---- ablation, size curve, sensitivity (same m, same r) ------------------------------------------
    if m > 0 and parts & {"ablation", "size"}:
        F = cal["F"]
        topR = torch.argsort(Rp, descending=True)[:m]
        coreF = F[kcenter(Zp[F], m, device=dev)]
        randF = [F[torch.randperm(len(F), generator=torch.Generator().manual_seed(k))[:m]] for k in SEEDS]
        if "ablation" in parts:
            add_capped("ablation", "ReCover (cover of F)", M, cal)
            add_capped("ablation", "Top-R in F", topR, cal)
            add_capped("ablation", "Coreset in F", coreF, cal)
            for k in SEEDS:
                add_capped("ablation", f"Random in F s{k}", randF[k], cal, seed=k)
            coreT = core[:m] if m <= len(core) else kcenter(Zp, m, device=dev)   # k-center prefixes are coresets
            add_capped("ablation", "Coreset in TRAIN", coreT, cal)
            for k in SEEDS:
                add_capped("ablation", f"Random in TRAIN s{k}",
                           torch.randperm(len(Rp), generator=torch.Generator().manual_seed(k))[:m], cal, seed=k)
            add_capped("ablation", "All of F (no compression)", F, cal)
            strict = cover(Zp, torch.nonzero(Rp > cal["tau"]).flatten(), cal["r"], dev, cfg["recover"]["max_links"])
            add_capped("ablation", "Cover of strict errors (R > tau)", strict, cal)
        if "size" in parts:
            for frac in FRACTIONS:
                k = max(1, round(frac * m))
                for name, ix in [("ReCover (cover of F)", M), ("Top-R in F", topR), ("Coreset in F", coreF)]:
                    add_capped("size", name, ix[:k], cal, frac=frac)
                for j in SEEDS:
                    add_capped("size", f"Random in F s{j}", randF[j][:k], cal, frac=frac, seed=j)

    if m > 0 and "sensitivity" in parts:
        for key, values in SENSITIVITY.items():
            for v in values:
                s2 = {**s, key: v}
                cal2 = calibrate(Zp, Rp, Zc, Rca, dev, **s2)
                M2 = cover(Zp, cal2["F"], cal2["r"], dev, cfg["recover"]["max_links"])
                add_capped("sensitivity", f"ReCover {key}={v}", M2, cal2, **s2)

    # ---- generic memories with their own radius (same rule as ReCover: 10 % of CAL patches within r) ------
    if m > 0 and "radius" in parts:
        coreT = core[:m] if m <= len(core) else kcenter(Zp, m, device=dev)
        add_capped("radius", "Coreset in TRAIN (own r)", coreT, {**cal, "r": own_radius(coreT)})
        for k in SEEDS:
            ix = torch.randperm(len(Rp), generator=torch.Generator().manual_seed(k))[:m]
            add_capped("radius", f"Random in TRAIN (own r) s{k}", ix, {**cal, "r": own_radius(ix)}, seed=k)

    # ---- image counts at the CAL threshold (deployment) ---------------------------------------------
    for row in ev.rows:
        row.update(dataset=ds, category=cat, run=out_dir.parent.name)
        img = ev.scores[f"{row['method']}|{row.get('mode', '')}|{row.get('seed', '')}|{row.get('size', '')}"]
        flag = img >= row["threshold_cal"]
        row.update(n_fp_cal=int(flag[ev.labels == 0].sum()), n_tp_cal=int(flag[ev.labels == 1].sum()),
                   n_normal=int((ev.labels == 0).sum()), n_anomalous=int((ev.labels == 1).sum()))

    # ---- qualitative + mechanism: corrected false alarms, kept defects, lost defects, and the reference used --
    key = lambda r: f"{r['method']}|{r.get('mode', '')}|{r.get('seed', '')}|{r.get('size', '')}"
    base, rec = ev.rows[0], ev.rows[1]
    sb, sr = ev.scores[key(base)], ev.scores[key(rec)]
    fb, fr = sb >= base["threshold_cal"], sr >= rec["threshold_cal"]
    pick = np.concatenate([np.where((ev.labels == 0) & fb & ~fr)[0][:4], np.where((ev.labels == 1) & fr)[0][:2],
                           np.where((ev.labels == 1) & fb & ~fr)[0][:2]]).astype(int)
    if "main" in parts and len(pick) and m > 0:
        dt, _ = dist(M)
        map_b, _ = postprocess(Rte[pick], det.crop, cfg["evaluation"], dev)
        map_r, _ = postprocess(capped(Rte[pick], dt[pick], cal["tau"], cal["r"]), det.crop, cfg["evaluation"], dev)
        Zpick = Zt.view(-1, L, D)[torch.as_tensor(pick)].reshape(-1, D)
        d_pick, j_pick = nearest(Zpick, Zp[M], "cos", dev, return_index=True)
        d_pick, j_pick = d_pick.view(len(pick), L), j_pick.view(len(pick), L)
        R_pick = Rte[pick].float()
        s_pick = capped(R_pick, d_pick, cal["tau"], cal["r"])
        is_def = torch.as_tensor(ev.labels[pick] == 1)
        kept = is_def & torch.as_tensor(fr[pick])
        score = torch.where(kept[:, None], R_pick, R_pick - s_pick)   # kept defect: its strongest patch
        patch = score.argmax(1)                                        # otherwise: the most corrected patch
        rows_ = torch.arange(len(pick))
        ref = M[j_pick[rows_, patch]]                                  # index into the TRAIN patches
        train_paths = np.array(paths("train"))
        np.savez_compressed(out_dir / f"{cat}_examples.npz", paths=np.array(paths("test"))[pick],
                            labels=ev.labels[pick], masks=ev.masks[pick], base=map_b.numpy(), recover=map_r.numpy(),
                            thr_base=base["threshold_cal"], thr_recover=rec["threshold_cal"],
                            grid=int(round(L ** 0.5)), crop=det.crop, resize=getattr(det, "resize", 448),
                            tau=cal["tau"], r=cal["r"], patch=patch.numpy(),
                            patch_R=R_pick[rows_, patch].numpy(), patch_s=s_pick[rows_, patch].numpy(),
                            patch_d=d_pick[rows_, patch].numpy(),
                            ref_path=train_paths[(ref // L).numpy()], ref_patch=(ref % L).numpy())

    # ---- save (rows of the tables not recomputed are kept) ------------------------------------------------
    diag = {"dataset": ds, "category": cat, "detector": det.name, "tau": cal["tau"], "tau_F": cal["tau_F"],
            "r": cal["r"], "n_train_patches": len(Rp), "n_F": len(cal["F"]), "n_F_strict": int((Rp > cal["tau"]).sum()),
            "memory_recover": m, "memory_fraction": m / len(Rp), "memory_mb_fp16": m * D * 2 / 2 ** 20,
            "build_recover_s": build_recover, "build_coreset_s": build_core, "patches_per_image": L,
            "model": args.model_name or ds, "total_min": (time.time() - t_start) / 60, **s}
    old_json, old_npz = out_dir / f"{cat}.json", out_dir / f"{cat}.npz"
    have_old = old_json.exists() and old_npz.exists()
    done = parts if have_old else parts | {"main"}                   # a new category always gets its main table
    rows = [r for r in ev.rows if r["table"] in done]
    scores = {k: v for k, v in ev.scores.items() if k.split("|")[1] in done}
    if have_old:                                                     # keep the tables that were not recomputed
        rows += [r for r in json.load(open(old_json))["rows"] if r["table"] not in done]
        z = np.load(old_npz)
        scores = {**{k: z[k] for k in z.files if k != "labels" and k.split("|")[1] not in done}, **scores}
    rows = sorted(rows, key=lambda r: r["table"] != "main")         # main rows first, order kept
    json.dump({"rows": rows, "diagnostics": diag}, open(old_json, "w"), indent=1, default=float)
    np.savez_compressed(old_npz, labels=ev.labels, **scores)
    torch.save({"detector": det.name, "model": args.model_name or ds, "tau": cal["tau"], "r": cal["r"],
                "recover": Zp[M].clone(), "recover_index": M.clone(), "patches_per_image": L,
                "train_paths": paths("train"), "patchcore": bank,
                "thresholds": {r["method"]: r["threshold_cal"] for r in rows if r["table"] == "main"}},
               mem_dir / f"{cat}.pt")
    return rows, diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", required=True, choices=["dinomaly", "rd4ad"])
    ap.add_argument("--dataset", required=True, help="a dataset of config.yaml (mvtec, visa, openad, btad, mpdd)")
    ap.add_argument("--category", nargs="*")
    ap.add_argument("--parts", nargs="*", choices=ALL_PARTS,
                    help="tables to (re)compute (default: all for dinomaly, main for rd4ad)")
    ap.add_argument("--patchcore", action=argparse.BooleanOptionalAction, default=None,
                    help="PatchCore baseline (default: on for dinomaly runs without --tag)")
    ap.add_argument("--model-name", help="detector checkpoint name in work/models (default: the dataset)")
    ap.add_argument("--tag", help="suffix of the output folder, e.g. seed2 -> results/final/dinomaly_seed2/")
    ap.add_argument("--force", action="store_true", help="recompute the chosen tables even if they exist")
    ap.add_argument("--config", default="config.yaml")
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k}", type=float, default=v)
    args = ap.parse_args()
    args.parts = args.parts or (ALL_PARTS if args.detector == "dinomaly" else ["main"])
    args.patchcore = (args.detector == "dinomaly" and not args.tag) if args.patchcore is None else args.patchcore

    cfg = load_config(args.config)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = cfg["runtime"].get("tf32", True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    det = get_detector(args.detector, cfg, dev)
    run = args.detector + (f"_{args.tag}" if args.tag else "")
    out_dir = cfg["results"] / "final" / run / args.dataset
    mem_dir = cfg["work"] / "final_memories" / run / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    mem_dir.mkdir(parents=True, exist_ok=True)

    for cat in args.category or categories(cfg, args.dataset):
        files = [out_dir / f"{cat}.json", out_dir / f"{cat}.npz", mem_dir / f"{cat}.pt"]
        if all(f.exists() for f in files) and not args.force:
            have = {r["table"] for r in json.load(open(files[0]))["rows"]}
            if set(args.parts) <= have:
                print(f"{args.dataset}/{cat}: already done (use --force to recompute)")
                continue
        rows, d = run_category(cfg, det, args.dataset, cat, args, dev, out_dir, mem_dir)
        main_rows = {r["method"]: r for r in rows if r["table"] == "main"}
        b, rc = main_rows[det.name], main_rows[f"{det.name} + ReCover"]
        print(f"{args.dataset}/{cat}: memory {d['memory_recover']} ({100 * d['memory_fraction']:.2f} %)"
              f" | AUROC {b.get('auroc', np.nan):.3f} -> {rc.get('auroc', np.nan):.3f}"
              f" | CAL: FPR {b.get('fpr_cal', np.nan):.3f} -> {rc.get('fpr_cal', np.nan):.3f},"
              f" recall {b.get('recall_cal', np.nan):.3f} -> {rc.get('recall_cal', np.nan):.3f} | {d['total_min']:.1f} min",
              flush=True)

    rows = [r for f in sorted(out_dir.glob("*.json")) for r in json.load(open(f))["rows"]]
    df = pd.DataFrame(rows)
    df.to_csv(cfg["results"] / "final" / f"{run}_{args.dataset}.csv", index=False)
    main_df = df[df.table == "main"]
    print("\nMain table, mean over categories:")
    print(main_df.groupby("method", sort=False)[["size", "auroc", "fpr_cal", "recall_cal"]].mean().round(3).to_string())
    print(f"\nwritten: {out_dir}  ->  then run: python report.py")


if __name__ == "__main__":
    main()
