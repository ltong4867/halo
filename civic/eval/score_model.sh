#!/usr/bin/env bash
# Score one model (base or PEFT LoRA adapter) on the held-out civic test split and print summary.csv.
#
# Usage:
#   bash civic/eval/score_model.sh NAME [ADAPTER] [SEED]
#     NAME     Model label; outputs go to $CIVIC_OUT/score/<NAME>-s<SEED>.
#     ADAPTER  Optional local directory or Hugging Face repo id of a PEFT LoRA adapter (empty for base).
#     SEED     Optional integer seed for generation (default: 0). Runs once per seed; invoke again for more seeds.
#
# Requirements:
#   - 1 GPU with 80 GB+ VRAM (for google/gemma-4-26B-A4B-it in bfloat16 via transformers).
#   - Stock Halo training image (public.ecr.aws/whitecircle/halo:blackwell-1.3.1), which ships torch,
#     transformers 5.26, peft, and the White Circle offline scorer.
#   - Environment variables OPENAI_API_KEY (faithfulness reader and readability judge) and WHITECIRCLE_API_KEY
#     (policy checklist) set before invocation.
#   - Optional overrides: CIVIC_OUT (default $TMPDIR/civic, outside the repository), CIVIC_DATA (default
#     $CIVIC_OUT/eval_data), CIVIC_POLICY_CONFIG (default configs/civic/policy_score.yaml; the White Circle
#     environment and policy IDs there belong to the submitting account, so another account points this at a copy
#     holding the IDs that `halo run create-whitecircle-policies` printed for civic/policies/checklist.json) and
#     CIVIC_DATASET (default notindependentwhoisthat/civic-plain-qa).

set -euo pipefail

if [[ $# -lt 1 || $# -gt 3 ]]; then
  echo "Usage: bash civic/eval/score_model.sh NAME [ADAPTER] [SEED]" >&2
  exit 2
fi

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  echo "Error: OPENAI_API_KEY must be set in the environment." >&2
  exit 1
fi

if [[ -z "${WHITECIRCLE_API_KEY:-}" ]]; then
  echo "Error: WHITECIRCLE_API_KEY must be set in the environment." >&2
  exit 1
fi

NAME="$1"
ADAPTER="${2:-}"
SEED="${3:-0}"

CIVIC_OUT="${CIVIC_OUT:-${TMPDIR:-/tmp}/civic}"
DATA="${CIVIC_DATA:-$CIVIC_OUT/eval_data}"
POLICY_CONFIG="${CIVIC_POLICY_CONFIG:-configs/civic/policy_score.yaml}"
DATASET="${CIVIC_DATASET:-notindependentwhoisthat/civic-plain-qa}"
OUT="$CIVIC_OUT/score/${NAME}-s${SEED}"

if [[ ! -f "$DATA/prompts_eval.parquet" || ! -f "$DATA/civic_docs.parquet" || ! -f "$DATA/qa_eval.jsonl" ]]; then
  mkdir -p "$DATA"
  python -c '
import shutil
import sys
import tempfile
from pathlib import Path
from huggingface_hub import hf_hub_download

data_dir = Path(sys.argv[1])
repo_id = sys.argv[2]
files = ("prompts_eval.parquet", "civic_docs.parquet", "qa_eval.jsonl")
with tempfile.TemporaryDirectory(dir=data_dir) as tmp:
    tmp_dir = Path(tmp)
    for filename in files:
        cached = hf_hub_download(repo_id=repo_id, filename=f"eval/{filename}", repo_type="dataset")
        shutil.copy2(cached, tmp_dir / filename)
    for filename in files:
        shutil.move(str(tmp_dir / filename), data_dir / filename)
' "$DATA" "$DATASET"
fi

for required in prompts_eval.parquet civic_docs.parquet qa_eval.jsonl; do
  if [[ ! -f "$DATA/$required" ]]; then
    echo "Error: required eval file missing: $DATA/$required" >&2
    exit 1
  fi
done

mkdir -p "$OUT"

GEN_ARGS=(
  --prompts "$DATA/prompts_eval.parquet"
  --docs "$DATA/civic_docs.parquet"
  --split test
  --langs es,zh
  --samples 1
  --temperature 0.7
  --seed "$SEED"
  --model-name "$NAME"
  --out "$OUT/gen.jsonl"
)
if [[ -n "$ADAPTER" ]]; then
  GEN_ARGS+=(--adapter "$ADAPTER")
fi

python -m civic.eval.generate_hf "${GEN_ARGS[@]}"

python -m civic.eval.run_eval \
  --generations "$OUT/gen.jsonl" \
  --split test \
  --langs es,zh \
  --qa "$DATA/qa_eval.jsonl" \
  --docs "$DATA/civic_docs.parquet" \
  --out "$OUT/score" \
  --api openai \
  --reader-model gpt-4.1-mini-2025-04-14 \
  --reader-provider openai \
  --judge-model gpt-5.6-luna \
  --judge-provider openai \
  --concurrency 16 \
  --max-invalid-share 0.5

python -m civic.reward.policy_rows to-rows \
  --generations "$OUT/gen.jsonl" \
  --prompts "$DATA/prompts_eval.parquet" \
  --out "$OUT/policy_rows.jsonl"

python scripts/before_training/score_offline_grpo.py "$POLICY_CONFIG" \
  --input "$OUT/policy_rows.jsonl" \
  --output "$OUT/policy_scored.jsonl"

python -m civic.reward.policy_rows from-scored \
  --scored "$OUT/policy_scored.jsonl" \
  --out "$OUT/policy.jsonl"

python -m civic.eval.finalize \
  --run "${NAME}=${OUT}/score" \
  --policy "${NAME}=${OUT}/policy.jsonl" \
  --baseline "$NAME" \
  --out "$OUT/final"

cat "$OUT/final/summary.csv"

python -c '
import json
import sys
from pathlib import Path

meta = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
name = sys.argv[2]
c = meta["counts"][name]
items = c["items"]
valid = c["valid"]
policy_unscored = c["policy_unscored"]
excluded_prompts = c["excluded_prompts"]
print(
    f"counts ({name}): items={items} valid={valid} "
    f"invalid={items - valid} policy_unscored={policy_unscored} "
    f"excluded_prompts={excluded_prompts}"
)
' "$OUT/final/finalize_meta.json" "$NAME"
