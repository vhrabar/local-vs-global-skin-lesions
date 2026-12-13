#!/bin/bash
set -euo pipefail

runs=${1:-runs}
notes=${2:-"runs $(date +%F)"}
only=${3:-}
meta=configs/kaggle

kg() { uv run --no-sync kaggle "$@"; }
field() { python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$1" "$2"; }

handle="$(field $meta/model-metadata.json ownerSlug)/$(field $meta/model-metadata.json slug)"

stage=$(mktemp -d -p "$runs" .kaggle-XXXX)
trap 'rm -rf "$stage"' EXIT
mkdir "$stage/.get"

if ! kg models get "$handle" -p "$stage/.get" >/dev/null 2>&1; then
  echo "creating model $handle"
  kg models create -p "$meta"
fi

for json in "$meta"/*.json; do
  model=$(basename "$json" .json)
  [ "$model" = model-metadata ] && continue
  [ -n "$only" ] && [[ " $only " != *" $model "* ]] && continue
  dir="$stage/$model"
  mkdir -p "$dir"
  cp "$json" "$dir/model-instance-metadata.json"

  if [ "$model" = results ]; then
    if ! cp "$runs"/results_*.csv "$dir/"; then
      echo "skip results: no $runs/results_*.csv"
      continue
    fi
  else
    if [ ! -d "$runs/$model" ]; then
      echo "skip $model: no $runs/$model"
      continue
    fi
    cp -rl "$runs/$model"/*/ "$dir/"
    cp "$runs"/results_*.csv "$dir/" 2>/dev/null || true
  fi

  variation="$handle/$(field "$json" framework)/$(field "$json" instanceSlug)"
  if kg models variations get "$variation" -p "$stage/.get" >/dev/null 2>&1; then
    echo "new version of $variation"
    kg models variations update -p "$dir"  # versions create keeps the old overview/usage
    kg models variations versions create "$variation" -p "$dir" -n "$notes" -r tar --ignore-patterns last.pt \
      || kg models variations create -p "$dir" -r tar --ignore-patterns last.pt
  else
    echo "creating $variation"
    kg models variations create -p "$dir" -r tar --ignore-patterns last.pt
  fi
done
