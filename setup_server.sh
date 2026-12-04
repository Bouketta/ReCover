#!/usr/bin/env bash
# One-time setup on the server (about 15 min, most of it is the VisA download).
#   1. Python environment .venv   2. official Dinomaly code   3. VisA dataset   4. check GPU and weights
# Usage:  bash setup_server.sh            (reads data_root from config.yaml)
set -euo pipefail
cd "$(dirname "$0")"

DATA=$(awk '/^  data_root:/ {print $2}' config.yaml)
TORCH_CUDA=${TORCH_CUDA:-cu121}           # change to cu118 if `nvidia-smi` shows a CUDA version < 12.1
echo "datasets folder: $DATA"

# 1. Python environment: .venv inside this project folder ------------------------------------------
[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision --index-url "https://download.pytorch.org/whl/${TORCH_CUDA}"
pip install timm==0.9.12 numpy scipy scikit-learn scikit-image pandas matplotlib pyyaml \
            opencv-python-headless tqdm nvidia-ml-py tabulate colorama

# 2. Dinomaly (official code, used as is) ----------------------------------------------------------
[ -d Dinomaly ] || git clone --depth 1 https://github.com/guojiajeremy/Dinomaly.git

# 3. VisA (MVTec AD and Open-AD are expected to be already in $DATA) ---------------------------------
if [ ! -d "$DATA/VisA_pytorch/1cls" ]; then
    mkdir -p "$DATA/VisA"
    [ -f "$DATA/VisA/VisA_20220922.tar" ] || \
        wget -c -O "$DATA/VisA/VisA_20220922.tar" https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar
    tar -xf "$DATA/VisA/VisA_20220922.tar" -C "$DATA/VisA"
    python Dinomaly/prepare_data/prepare_visa.py --split-type 1cls --data-folder "$DATA/VisA" \
        --save-folder "$DATA/VisA_pytorch" --split-file Dinomaly/prepare_data/split_csv/1cls.csv
    rm "$DATA/VisA/VisA_20220922.tar"
fi

# 4. Check: GPU, datasets, pretrained weights (DINOv2-R ViT-B/14 and WideResNet-50 are downloaded once) --
python - <<'EOF'
import torch
from data import load_config, categories, category_root, scan_category
from networks import build_dinomaly, WideResNetPatches
cfg = load_config()
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE (training will not work)")
for ds, d in cfg["datasets"].items():
    bad = []
    for c in categories(cfg, ds):
        try:
            train, test = scan_category(category_root(cfg, ds, c), d)
            assert train and any(t["label"] for t in test) and not all(t["label"] for t in test)
        except Exception:
            bad.append(c)
    print(f"{ds:7s}:", "ok" if not bad else f"no train / normal test / anomalous test images in {bad}")
build_dinomaly(cfg); WideResNetPatches()
print("pretrained weights: ok")
EOF
echo "Setup finished. Next: source .venv/bin/activate && python data.py"
