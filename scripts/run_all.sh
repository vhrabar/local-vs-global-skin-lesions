#!/bin/bash
set -o pipefail

models="vit unet resnet18 resnet34 resnet50"
folds=(0 1 2 3 4)
group=${1:-cuda}
upload=${2:-1}

mkdir -p logs
: > logs/failed.txt

for m in $models; do
  for cfg in configs/models/$m.toml configs/models/${m}_scratch.toml; do
    for f in "${folds[@]}"; do
      echo "=== $cfg fold=$f"
      uv run --group $group lvg train --config $cfg data.fold=$f 2>&1 | tee logs/$(basename $cfg .toml)_f${f}.log || echo "FAILED $cfg $f" >> logs/failed.txt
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
