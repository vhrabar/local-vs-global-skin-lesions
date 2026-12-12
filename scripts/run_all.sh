#!/bin/bash
set -o pipefail

models="vit unet"
folds=(0 1 2 3 4)
seed=0
group=${1:-cuda}
upload=${2:-1}

mkdir -p logs

for m in $models; do
  for pt in true false; do
    for f in "${folds[@]}"; do
      echo "=== $m pretrained=$pt fold=$f"
      uv run --group $group lvg train model.name=$m model.pretrained=$pt data.fold=$f train.seed=$seed 2>&1 | tee logs/${m}_${pt}_f${f}.log || echo "FAILED $m $pt $f" >> logs/failed.txt
    done
  done
  if [ "$upload" = 1 ]; then
    ./scripts/upload_kaggle.sh runs "$m $(date +%F)" $m > logs/upload_${m}.log 2>&1 || echo "UPLOAD FAILED $m" >> logs/failed.txt
  fi
done

uv run --group $group lvg export --split val
uv run --group $group lvg export --split test

if [ "$upload" = 1 ]; then
  ./scripts/upload_kaggle.sh runs "final results $(date +%F)" results > logs/upload_results.log 2>&1 || echo "UPLOAD FAILED results" >> logs/failed.txt
fi
echo done
cat logs/failed.txt 2>/dev/null
