#!/usr/bin/env bash
# ReCover: final evaluation, from the trained models to the paper tables and figures.
#
#   bash final.sh                  carpet TEST images replaced by the originals (usual case)
#   CARPET_TRAIN=1 bash final.sh   carpet TRAIN images had also been modified: retrains the shared Dinomaly
#                                  MVTec model and RD4AD carpet, then re-evaluates all of MVTec (several hours)
#
# Results that are out of date are recomputed once (markers in work/logs/); everything else is reused:
#   carpet images replaced by the originals   -> carpet re-evaluated
#   masks now follow each detector's crop     -> every RD4AD category with masks re-evaluated (no retraining)
# Log: work/logs/final.log
set -euo pipefail
cd "$(dirname "$0")"
[ -f .venv/bin/activate ] && source .venv/bin/activate
mkdir -p work/logs
exec > >(tee -a work/logs/final.log) 2>&1
echo "=== final.sh  $(date)"
M=work/logs

if [ "${CARPET_TRAIN:-0}" = "1" ] && [ ! -f $M/.carpet_train_done ]; then
    echo "--- 0/5  carpet TRAIN images changed: retrain the models that used them"
    cp -n work/models/mvtec.pth work/models/mvtec_before_carpet_fix.pth || true
    python train.py --dataset mvtec
    python rd4ad.py --dataset mvtec --category carpet --force
    python evaluate.py --detector dinomaly --dataset mvtec --force     # shared model: every category changes
    touch $M/.carpet_train_done $M/.carpet_done
fi

echo "--- 1/5  Dinomaly, MVTec carpet with the original images (once)"
if [ ! -f $M/.carpet_done ]; then
    python evaluate.py --detector dinomaly --dataset mvtec --category carpet --force
    touch $M/.carpet_done
fi

echo "--- 2/5  RD4AD, masks aligned with its crop: re-evaluate MVTec and VisA (once, no retraining)"
if [ ! -f $M/.rd4ad_masks_done ]; then
    python evaluate.py --detector rd4ad --dataset mvtec --force
    python evaluate.py --detector rd4ad --dataset visa --force
    touch $M/.rd4ad_masks_done
fi

echo "--- 3/5  anything still missing (complete categories are reused)"
for det in dinomaly rd4ad; do
    for ds in mvtec visa openad; do
        python evaluate.py --detector "$det" --dataset "$ds"
    done
done

echo "--- 4/5  inference cost on this machine (Open-AD, batch 1)"
HW=results/final/hardware_server.csv
grep -qs "Dinomaly + ReCover" "$HW" || python bench.py --detector dinomaly --dataset openad --device-name server
grep -qs "RD4AD + ReCover"    "$HW" || python bench.py --detector rd4ad    --dataset openad --device-name server

echo "--- 5/5  tables and figures"
python report.py

echo "=== done: open results/paper/RESULTS.md"
