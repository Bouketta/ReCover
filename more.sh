#!/usr/bin/env bash
# ReCover: complementary results, done once each (markers in work/logs/). Log: work/logs/more.log
#
#   1. pixel AP and pixel F1-max + data for the mechanism figure (main tables recomputed, other tables kept)
#   2. control: generic memories with their own radius (Dinomaly)
#   3. (optional) training seeds: WITH_SEEDS=1 bash more.sh  -> Dinomaly retrained with seeds 2 and 3 on Open-AD
#   4. tables and figures (results/paper/)
set -euo pipefail
cd "$(dirname "$0")"
[ -f .venv/bin/activate ] && source .venv/bin/activate
mkdir -p work/logs
exec > >(tee -a work/logs/more.log) 2>&1
echo "=== more.sh  $(date)"
M=work/logs

echo "--- 1/4  pixel AP / F1-max and mechanism data: main tables again (once)"
if [ ! -f $M/.pixel_ap_done ]; then
    for ds in mvtec visa openad; do
        python evaluate.py --detector dinomaly --dataset "$ds" --parts main --force
        python evaluate.py --detector rd4ad    --dataset "$ds" --parts main --force
    done
    touch $M/.pixel_ap_done
fi

echo "--- 2/4  generic memories with their own radius (Dinomaly)"
for ds in mvtec visa openad; do
    python evaluate.py --detector dinomaly --dataset "$ds" --parts radius
done

if [ "${WITH_SEEDS:-0}" = "1" ]; then
    echo "--- 3/4  training seeds 2 and 3 (Open-AD)"
    for seed in 2 3; do
        [ -f work/models/openad_seed${seed}.pth ] || python train.py --dataset openad --seed $seed --name openad_seed${seed}
        python evaluate.py --detector dinomaly --dataset openad --model-name openad_seed${seed} --tag seed${seed} --parts main
    done
fi

echo "--- 4/4  tables and figures"
python report.py
echo "=== done: open results/paper/RESULTS.md"
