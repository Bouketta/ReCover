"""Inference cost of each method, one image at a time (batch 1), each method alone in a fresh process.

    python bench.py --detector dinomaly --dataset openad --device-name server
    python bench.py --detector rd4ad --dataset openad --device-name server
    python bench.py --detector dinomaly --dataset openad --device-name jetson --fp16
Needs the memories written by evaluate.py (work/final_memories/<detector>/<dataset>/<category>.pt).
Output: results/final/hardware_<device-name>.csv (rows of the same device/detector/method are replaced).

Methods: detector alone | detector + ReCover | PatchCore (dinomaly runs only).
Measured: latency (median and 95th percentile, ms), throughput (images/s), time per stage (preprocess = read +
resize + normalise on CPU, transfer, encoder, decoder, memory search, score = map + image score), peak GPU memory
(MB), weights (MB, parameters), memory bank (patches, MB), mean power (W) and energy per image (J).
Power: NVML on a desktop GPU (GPU board only); on a Jetson the INA3221 sensors (whole module input when available).
Protocol: --warmup images (default 50) not timed, then --n images (default 500), test images in a loop.
"""
import argparse
import glob
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from data import get_split, image_transform, load_config
from metrics import postprocess


# ----------------------------------------------------------------------------- power
class PowerMeter:
    """Mean power (W) sampled in a background thread: NVML, else Jetson INA3221 (sysfs), else nothing."""

    def __init__(self, period=0.01):
        self.period, self.samples, self.read, self.source = period, [], None, "none"
        try:
            import pynvml
            pynvml.nvmlInit()
            h = pynvml.nvmlDeviceGetHandleByIndex(0)
            self.read, self.source = (lambda: pynvml.nvmlDeviceGetPowerUsage(h) / 1000), "nvml (GPU board)"
            return
        except Exception:
            pass
        iio = sorted(glob.glob("/sys/bus/i2c/drivers/ina3221x/*/iio:device*/in_power*_input"))
        if iio:                                                     # Jetson Xavier / TX2 (JetPack 4): mW per rail
            rails = []
            for f in iio:
                k = Path(f).name[len("in_power"):-len("_input")]
                lab = Path(f).parent / f"rail_name_{k}"
                rails.append((f, lab.read_text().strip() if lab.exists() else f"rail{k}"))
            total = [r for r in rails if "IN" in r[1].upper()]      # VDD_IN / POM_5V_IN = whole module input
            use = total[:1] or rails[:1]
            self.read = lambda: sum(float(open(f).read()) for f, _ in use) / 1000
            self.source = "jetson ina3221 (" + ", ".join(n for _, n in use) + ")"
            return
        hw = sorted(glob.glob("/sys/bus/i2c/drivers/ina3221/*/hwmon/hwmon*"))
        chans = []
        for d in hw:                                                # Jetson Orin (JetPack 5+): mV and mA per channel
            for v in sorted(glob.glob(f"{d}/in[1-9]_input")):
                k = Path(v).name[2]
                lab = Path(f"{d}/in{k}_label")
                chans.append((v, f"{d}/curr{k}_input", lab.read_text().strip() if lab.exists() else f"ch{k}"))
        total = [c for c in chans if "IN" in c[2].upper() and ("VDD_IN" in c[2].upper() or "VIN" in c[2].upper())]
        use = total[:1] or chans
        if use:
            self.read = lambda: sum(float(open(v).read()) * float(open(c).read()) for v, c, _ in use) / 1e6
            self.source = "jetson ina3221 (" + ", ".join(c[2] for c in use) + ")"

    def __enter__(self):
        self.samples, self.run = [], True
        if self.read:
            self.t = threading.Thread(target=self._loop, daemon=True)
            self.t.start()
        return self

    def _loop(self):
        while self.run:
            try:
                self.samples.append(self.read())
            except Exception:
                pass
            time.sleep(self.period)

    def __exit__(self, *a):
        self.run = False
        if self.read:
            self.t.join()

    @property
    def watts(self):
        return float(np.mean(self.samples)) if self.samples else np.nan


# ----------------------------------------------------------------------------- one method, one process
def measure(args, method):
    from detectors import get_detector
    from recover_core import capped
    cfg = load_config(args.config)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cuda = dev == "cuda"
    mem = torch.load(cfg["work"] / "final_memories" / args.detector / args.dataset / f"{args.category}.pt",
                     map_location="cpu", weights_only=False)
    tau, r = mem["tau"], mem["r"]
    det = get_detector(args.detector, cfg, dev)
    pc = method == "PatchCore"
    if pc:
        if mem["patchcore"] is None:
            return None
        from networks import WideResNetPatches
        net, crop, transform = WideResNetPatches().to(dev).eval(), 224, image_transform(256, 224)
        bank = mem["patchcore"].to(dev).float()
        params = net
    else:
        det.load(args.dataset, args.category)
        net, crop, transform = None, det.crop, det.transform
        bank = mem["recover"].to(dev).float() if method.endswith("+ ReCover") else None
        params = det.model
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    weights_mb = sum(p.numel() * p.element_size() for p in params.parameters()) / 2 ** 20
    n_params = sum(p.numel() for p in params.parameters()) / 1e6
    ev = cfg["evaluation"]
    amp = torch.autocast("cuda", dtype=torch.float16) if (args.fp16 and cuda) else torch.autocast("cpu", enabled=False)

    def sync():
        if cuda:
            torch.cuda.synchronize()
        return time.perf_counter()

    @torch.no_grad()
    def pipeline(path):
        t = dict.fromkeys(["preprocess", "transfer", "encoder", "decoder", "search", "score"], 0.)
        t0 = time.perf_counter()
        x = transform(Image.open(path).convert("RGB"))[None]
        t1 = time.perf_counter(); t["preprocess"] = t1 - t0
        x = x.to(dev)
        t2 = sync(); t["transfer"] = t2 - t1
        with amp:
            if pc:
                f = net(x)[0].float()
                t3 = sync(); t["encoder"] = t3 - t2
                s = torch.cdist(f, bank).min(1).values[None]
                t4 = sync(); t["search"] = t4 - t3
            else:
                state, z = det.encode(x)
                t3 = sync(); t["encoder"] = t3 - t2
                R = det.decode(state).float()
                t4 = sync(); t["decoder"] = t4 - t3
                if bank is not None:
                    d = (1 - z[0].float() @ bank.T).clamp_(0, 2).min(1).values[None]
                    s = capped(R, d, tau, r)
                else:
                    s = R
                t5 = sync(); t["search"] = t5 - t4
                t4 = t5
        postprocess(s.float(), crop, ev, dev)
        t["score"] = sync() - t4
        return {k: 1000 * v for k, v in t.items()}

    test = [t["path"] for t in get_split(cfg, args.dataset, args.category)["test"]]
    seq = [test[i % len(test)] for i in range(args.warmup + args.n)]
    for p in seq[:args.warmup]:
        pipeline(p)
    stages = []
    with PowerMeter() as pm:
        t0 = time.perf_counter()
        for p in seq[args.warmup:]:
            stages.append(pipeline(p))
        wall = time.perf_counter() - t0
    st = pd.DataFrame(stages)
    total = st.sum(axis=1)
    return {"device": args.device_name, "hardware": torch.cuda.get_device_name(0) if cuda else "cpu",
            "precision": "mixed fp16 (autocast)" if args.fp16 and cuda else "fp32", "detector": args.detector,
            "dataset": args.dataset, "category": args.category, "method": method,
            "latency_median_ms": total.median(), "latency_p95_ms": total.quantile(0.95),
            "images_per_s": args.n / wall, **{f"{k}_ms": st[k].median() for k in st},
            "peak_gpu_mb": torch.cuda.max_memory_allocated() / 2 ** 20 if cuda else np.nan,
            "weights_mb": weights_mb, "params_m": n_params,
            "memory_patches": 0 if bank is None else len(bank),
            "memory_mb_fp32": 0 if bank is None else bank.numel() * 4 / 2 ** 20,
            "power_w": pm.watts, "energy_j_per_image": pm.watts * wall / args.n, "power_source": pm.source,
            "n_images": args.n, "warmup": args.warmup}


def main():
    from data import categories
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", default="dinomaly", choices=["dinomaly", "rd4ad"])
    ap.add_argument("--dataset", default="openad")
    ap.add_argument("--category", help="default: first category of the dataset")
    ap.add_argument("--device-name", required=True, help="label of the machine, e.g. server or jetson-orin")
    ap.add_argument("--fp16", action="store_true", help="half precision (autocast)")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--methods", nargs="*", help="default: detector, detector + ReCover (+ PatchCore for dinomaly)")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    args = ap.parse_args()
    cfg = load_config(args.config)
    args.category = args.category or categories(cfg, args.dataset)[0]

    if args.worker:                                              # child process: one method
        print("RESULT " + json.dumps(measure(args, args.worker), default=float), flush=True)
        return

    det = {"dinomaly": "Dinomaly", "rd4ad": "RD4AD"}[args.detector]
    methods = args.methods or [det, f"{det} + ReCover"] + (["PatchCore"] if args.detector == "dinomaly" else [])
    rows = []
    for m in methods:
        cmd = [sys.executable, __file__, "--worker", m] + [a for a in sys.argv[1:] if a != "--worker"]
        out = subprocess.run(cmd, capture_output=True, text=True)
        line = [l for l in out.stdout.splitlines() if l.startswith("RESULT ")]
        if not line:
            print(f"{m}: failed\n{out.stderr[-2000:]}")
            continue
        r = json.loads(line[-1][7:])
        if r is None:
            print(f"{m}: skipped (no memory)")
            continue
        rows.append(r)
        print(f"{m:34s} {r['latency_median_ms']:7.1f} ms  {r['images_per_s']:6.1f} img/s  "
              f"peak {r['peak_gpu_mb']:7.0f} MB  {r['power_w']:6.1f} W  {r['energy_j_per_image']:.3f} J/img", flush=True)
    f = cfg["results"] / "final" / f"hardware_{args.device_name}.csv"
    f.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame(rows)
    if f.exists() and len(new):
        old = pd.read_csv(f)
        keys = ["device", "detector", "dataset", "category", "method", "precision"]
        old = old[~old.set_index(keys).index.isin(new.set_index(keys).index)]
        new = pd.concat([old, new])
    new.to_csv(f, index=False)
    print(f"written: {f}")


if __name__ == "__main__":
    main()
