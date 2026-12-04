"""Tidy the project: keep the final code, the trained models and the results of the paper; move everything else
into _archive_<date>/ (nothing is deleted; remove that folder yourself once you are sure).

    python clean_project.py           # shows what would move (nothing is changed)
    python clean_project.py --apply   # moves it
"""
import argparse
import datetime
import shutil
from pathlib import Path

import yaml

CODE = {"config.yaml", "data.py", "networks.py", "detectors.py", "rd4ad.py", "train.py", "metrics.py",
        "recover_core.py", "evaluator.py", "evaluate.py", "bench.py", "report.py", "final.sh",
        "clean_project.py", "README.md", "setup_server.sh"}


def size(p):
    if p.is_symlink() or p.is_file():
        return p.lstat().st_size
    return sum(f.lstat().st_size for f in p.rglob("*") if f.is_file() and not f.is_symlink())


def keep_rules(cfg, root):
    keep_top = set(CODE)
    inside = {}
    for key in ("data_root", "dinomaly_repo", "work_dir", "results_dir"):
        p = Path(cfg["paths"][key])
        p = (p if p.is_absolute() else root / p).resolve()
        try:
            rel = p.relative_to(root)
        except ValueError:                       # outside the project: never touched
            continue
        if rel.parts:
            keep_top.add(rel.parts[0])
            inside[key] = rel
    work = inside.get("work_dir", Path("work"))
    results = inside.get("results_dir", Path("results"))
    splits = set()
    for ds, d in cfg["datasets"].items():
        for cat in d["categories"] or [ds]:
            splits.add(f"{ds}_{cat}.json")
    keep_work = {"final_memories", "backbones"}
    keep_models = {f"{ds}.pth" for ds in cfg["datasets"]} | {"rd4ad"} \
        | {f"{ds}_seed{k}.pth" for ds in cfg["datasets"] for k in range(2, 10)}
    return keep_top, work, results, splits, keep_work, keep_models


def plan(root, cfg):
    keep_top, work, results, splits, keep_work, keep_models = keep_rules(cfg, root)
    if len(work.parts) != 1 or len(results.parts) != 1:
        raise SystemExit("work_dir and results_dir must be direct sub-folders of the project: tidy them by hand")
    move = []
    for p in sorted(root.iterdir()):
        if p.name.startswith(".") or p.name.startswith("_archive"):
            continue
        if p.name not in keep_top:
            move.append(p)
    w = root / work
    if w.exists():
        for p in sorted(w.iterdir()):
            if p.name in keep_work:
                continue
            if p.name == "splits":
                move += [f for f in sorted(p.iterdir()) if f.name not in splits]
            elif p.name == "models":
                move += [f for f in sorted(p.iterdir()) if f.name not in keep_models]
            elif p.name == "logs":
                move += [f for f in sorted(p.iterdir()) if not (f.name.startswith(".") or f.name.endswith(".log"))]
            else:
                move.append(p)
    r = root / results
    if r.exists():
        for p in sorted(r.iterdir()):
            if p.name == "paper":
                continue
            if p.name == "final":
                for f in sorted(p.iterdir()):
                    keep = (f.is_dir() and f.name.split("_")[0] in {"dinomaly", "rd4ad"}) or \
                           (f.suffix == ".csv" and (f.name.startswith("hardware_") or f.name.split("_")[0] in {"dinomaly", "rd4ad"}))
                    if not keep:
                        move.append(f)
            else:
                move.append(p)
    return move


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    root = Path(__file__).resolve().parent
    cfg = yaml.safe_load(open(root / "config.yaml"))
    move = plan(root, cfg)
    archive = root / f"_archive_{datetime.date.today():%Y%m%d}"
    total = 0
    for p in move:
        s = size(p)
        total += s
        print(f"{'move' if a.apply else 'would move'}  {p.relative_to(root)}  ({s / 2 ** 20:.1f} MB)")
        if a.apply:
            dest = archive / p.relative_to(root)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), str(dest))
    print(f"\n{len(move)} items, {total / 2 ** 30:.2f} GB "
          + (f"moved to {archive.name}/" if a.apply else "-> run with --apply to move them"))


if __name__ == "__main__":
    main()
