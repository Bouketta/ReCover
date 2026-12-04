"""Train one Dinomaly model per dataset (multi-class, official recipe).

    python train.py --dataset mvtec                  # TRAIN images  -> work/models/mvtec.pth
    python train.py --dataset mvtec --with-design    # TRAIN + DESIGN (control) -> work/models/mvtec_traindesign.pth
    python train.py --dataset mvtec --resume         # continue after an interruption
    python train.py --dataset openad --paths-json work/splits/newline.json --name openad_newline   # custom TRAIN list
A checkpoint (model, optimizer, scheduler, iteration) is written every 1000 iterations.
"""
import argparse
import random
import time

import numpy as np
import torch
import torch.nn as nn

from data import categories, get_split, load_config, loader
from networks import build_dinomaly, save_dinomaly, trainable

CKPT_EVERY = 1000


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="a dataset of config.yaml")
    ap.add_argument("--seed", type=int, help="training seed (default: runtime.seed of config.yaml)")
    ap.add_argument("--with-design", action="store_true", help="control model trained on TRAIN + DESIGN")
    ap.add_argument("--resume", action="store_true", help="continue from the last checkpoint")
    ap.add_argument("--iters", type=int, help="override the number of iterations (quick test)")
    ap.add_argument("--paths-json", help="JSON file whose key 'train' lists the training images (newline.py)")
    ap.add_argument("--name", help="model name (default: the dataset name)")
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ds = args.dataset
    name = args.name or (f"{ds}_traindesign" if args.with_design else ds)
    set_seed(cfg["runtime"]["seed"] if args.seed is None else args.seed)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = cfg["runtime"].get("tf32", True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    sets = ["train", "design"] if args.with_design else ["train"]
    if args.paths_json:
        import json
        paths = json.load(open(args.paths_json))["train"]
    else:
        paths = [p for cat in categories(cfg, ds) for s in sets for p in get_split(cfg, ds, cat)[s]]
    data = loader(cfg, paths, shuffle=True, drop_last=True)
    total = args.iters or cfg["datasets"][ds]["train_iters"]

    model = build_dinomaly(cfg).to(device)                             # also puts the Dinomaly repo on the path
    from optimizers import StableAdamW                                 # official Dinomaly components
    from utils import WarmCosineScheduler, global_cosine_hm_percent
    opt = StableAdamW([{"params": trainable(model).parameters()}], lr=2e-3, betas=(0.9, 0.999),
                      weight_decay=1e-4, amsgrad=True, eps=1e-10)
    sched = WarmCosineScheduler(opt, base_value=2e-3, final_value=2e-4, total_iters=total, warmup_iters=100)

    ckpt = cfg["work"] / "models" / f"{name}_checkpoint.pth"
    it = 0
    if args.resume and ckpt.exists():
        c = torch.load(ckpt, map_location="cpu", weights_only=False)
        trainable(model).load_state_dict(c["trainable"])
        opt.load_state_dict(c["opt"])
        sched.load_state_dict(c["sched"])
        it = c["it"]
        torch.set_rng_state(c["rng"])

    log_path = cfg["work"] / "logs" / f"train_{name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "a" if it else "w")

    def say(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    say(f"{name}: {len(paths)} images, {len(categories(cfg, ds))} categories, {total} iterations, {device}"
        + (f", resumed at {it}" if it else ""))
    t0, start, losses = time.time(), it, []
    model.train()
    while it < total:
        for x in data:
            en, de = model(x.to(device, non_blocking=True))
            p = min(0.9 * it / 1000, 0.9)                              # hard-mining schedule of Dinomaly
            loss = global_cosine_hm_percent(en, de, p=p, factor=0.1)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(trainable(model).parameters(), max_norm=0.1)
            opt.step()
            sched.step()
            losses.append(loss.item())
            it += 1
            if it % 200 == 0 or it == total:
                eta = (time.time() - t0) / (it - start) * (total - it) / 60
                say(f"iter {it:6d}/{total}  loss {np.mean(losses[-200:]):.4f}  eta {eta:5.1f} min")
            if it % CKPT_EVERY == 0 and it < total:
                ckpt.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"trainable": trainable(model).state_dict(), "opt": opt.state_dict(),
                            "sched": sched.state_dict(), "it": it, "rng": torch.get_rng_state()}, ckpt)
            if it == total:
                break

    out = cfg["work"] / "models" / f"{name}.pth"
    save_dinomaly(model, out)
    ckpt.unlink(missing_ok=True)
    say(f"saved {out}  ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
