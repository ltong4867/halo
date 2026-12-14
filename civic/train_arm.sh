#!/usr/bin/env bash
# Retrains one civic offline-GRPO arm from the public dataset, on one GPU in the Halo image:
#   bash civic/train_arm.sh <fixed|ptn|lagrangian|lagrangian_e3> [seed]
# It downloads offline_grpo_<arm>.jsonl from the Hub, checks it is the file the submitted adapters were trained on,
# and runs that arm's config with only its dataset path pointed at the download. Everything it writes goes under
# CIVIC_OUT (default $TMPDIR/civic, outside the repository): the adapter lands in runs/<arm>-s<seed>-<timestamp>.
set -euo pipefail

arm=${1:?usage: bash civic/train_arm.sh <fixed|ptn|lagrangian|lagrangian_e3> [seed]}
seed=${2:-42}
case "$arm" in
  fixed) expected=38b2bdb1b8231fed7e916d1b0f855ed2e7c70116e7edfb3bbe1a4a7004f62311 ;;
  ptn) expected=35aeba54ccfea0b93b4404fd55bbd6b4787606d0f64af101e2b318de37ce25a9 ;;
  lagrangian | lagrangian_e3) expected=02c2febaf7f410d71f4b59cec3877169c89625e2e070d662224ab20148d55161 ;;
  *) echo "unknown arm '$arm': use fixed, ptn, lagrangian or lagrangian_e3" >&2; exit 2 ;;
esac
repo=${CIVIC_DATASET_REPO:-notindependentwhoisthat/civic-plain-qa}
file=offline_grpo_${arm%_e3}.jsonl  # lagrangian_e3 trains on the lagrangian rows
out=${CIVIC_OUT:-${TMPDIR:-/tmp}/civic}
data_file=$out/data/$file

mkdir -p "$out/data"
python -c 'import shutil, sys; from huggingface_hub import hf_hub_download; shutil.copyfile(hf_hub_download(sys.argv[1], sys.argv[2], repo_type="dataset"), sys.argv[3])' \
  "$repo" "$file" "$data_file"
actual=$(sha256sum "$data_file" | cut -d' ' -f1)
if [ "$actual" != "$expected" ]; then
  echo "$file has sha256 $actual, expected $expected: $repo does not hold the submitted training data" >&2
  exit 1
fi

run=${arm}-s${seed}-$(date -u +%Y%m%dT%H%M%S)
output_dir=$out/runs/$run
config=$out/configs/$run.yaml
mkdir -p "$out/configs"
sed "s#^- outputs/civic/data/${file}\$#- ${data_file}#" "configs/civic/offline_${arm}.yaml" > "$config"
grep -qxF -- "- $data_file" "$config" || { echo "configs/civic/offline_${arm}.yaml names no dataset line to repoint" >&2; exit 1; }
python scripts/training/grpo/offline.py "$config" --seed="$seed" --output_dir="$output_dir"
echo "adapter checkpoints in $output_dir"
