#!/usr/bin/env bash
# Stage 3b: re-score failed candidates, arm datasets, six LoRA runs on Modal, val and test generations.
# Ran as ops/task.sh in a GitHub Actions job (commit 3d86ba86 of the private ops branch) from the ft-gemma checkout,
# with the API keys as repository secrets and OPS set to the directory that receives ops/out. Kept verbatim below.
# Task: stage 3. Arm datasets (hinged lagrangian), offline-GRPO LoRA training of fixed/ptn/lagrangian x seeds 42,43 on
# Modal, 3 sampled completions (T=0.7) per val and test prompt from base and every adapter, faithfulness, readability
# (eval judge) and White Circle policy scores, the noise-floor re-score of base on test, and finalize per split.
set -uo pipefail
D2="$OPS/out/data2"; C2="$OPS/out/cand2"; S2="$OPS/out/stage2"; S3="$OPS/out/stage3"; G="$S3/gen"
mkdir -p "$S3/arms" "$G" /tmp/d3
TAG=-v3; SEEDS=42,43; ARMS=fixed,ptn,lagrangian
RUNS=fixed-s42,fixed-s43,ptn-s42,ptn-s43,lagrangian-s42,lagrangian-s43
READER=(--reader-model qwen/qwen3-30b-a3b-instruct-2507 --reader-provider nebius)
EVAL_JUDGE=(--judge-model openai/gpt-5.6-luna --judge-provider openai)
curl -sSL https://github.com/gitleaks/gitleaks/releases/download/v8.28.0/gitleaks_8.28.0_linux_x64.tar.gz | tar -xz -C /tmp/d3 gitleaks
checkpoint() {
  /tmp/d3/gitleaks dir "$OPS/out" --redact --no-banner >/dev/null 2>&1 || { echo "gitleaks flagged outputs; not pushing"; return; }
  (cd "$OPS/.." && git add -f ops/out && git commit -qm "civic-run stage: $1" \
    && for i in 1 2 3 4; do git pull -q --rebase && git push -q && break; sleep $((i * 5)); done) || true
}
die() { echo "STOP: $1"; checkpoint "stopped: $1"; exit 1; }
pip install -q modal==1.7.0 2>&1 | tail -1
export PYTHONPATH="$PWD"

# Wait (up to 3 h) until OpenRouter accepts a judge call at the run's max_tokens: the balance ran out at 20:10 ET.
for i in $(seq 1 180); do
  code=$(python - <<'PY'
import os, httpx
body = {"model": "anthropic/claude-haiku-5.5", "max_tokens": 8192, "messages": [{"role": "user", "content": "Reply OK."}],
        "provider": {"order": ["anthropic"], "allow_fallbacks": False, "require_parameters": True}}
try:
    r = httpx.post("https://openrouter.ai/api/v1/chat/completions", json=body, timeout=90,
                   headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"})
    print(r.status_code)
except httpx.HTTPError as e:
    print(type(e).__name__)
PY
)
  echo "$(date -u +%H:%M) OpenRouter probe: $code"
  [ "$code" = 200 ] && break
  [ "$i" = 1 ] && checkpoint "waiting for OpenRouter credits (probe $code)"
  sleep 60
done
[ "$code" = 200 ] || die "OpenRouter still refuses calls after 3 h (last probe $code)"
cat "$D2/qa_train.jsonl" "$D2/qa_eval.jsonl" > /tmp/d3/qa_all.jsonl
# 0. Re-score the train/val candidates whose readability call failed (OpenRouter credits ran out at 20:10 ET), and
# merge them with the scored ones from run 49188928675.
TRAIN_JUDGE=(--judge-model anthropic/claude-haiku-5.5 --judge-provider anthropic)
for split in train val; do
  python - "$S3/cand_score_${split}/items.jsonl" "$C2/gen_${split}.jsonl" "/tmp/d3/redo_${split}.jsonl" <<'PY'
import json, sys
items, gens, out = sys.argv[1:]
failed = {(r["prompt_id"], r["sample"]) for r in map(json.loads, open(items)) if r["invalid_reason"]}
rows = [r for r in map(json.loads, open(gens)) if (r["prompt_id"], r.get("sample", 0)) in failed]
open(out, "w").writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
print(f"{len(rows)} of the {len(failed)} failed items to re-score")
PY
  timeout 90m python -m civic.eval.run_eval --generations "/tmp/d3/redo_${split}.jsonl" --split "$split" --langs es,zh \
    --qa "$D2/qa_train.jsonl" --docs "$D2/civic_docs.parquet" --out "/tmp/d3/redo_score_${split}" "${READER[@]}" \
    "${TRAIN_JUDGE[@]}" --concurrency 16 --max-invalid-share 0.05 > "/tmp/d3/redo_$split.log" 2>&1 \
    || { grep -v "HTTP Request" "/tmp/d3/redo_$split.log" | tail -20; die "re-scoring $split failed"; }
  mkdir -p "$S3/cand_full_${split}"
  python - "$S3/cand_score_${split}/items.jsonl" "/tmp/d3/redo_score_${split}/items.jsonl" "$S3/cand_full_${split}/items.jsonl" <<'PY'
import json, sys
first, redo, out = sys.argv[1:]
kept = [r for r in map(json.loads, open(first)) if not r["invalid_reason"]]
rows = kept + list(map(json.loads, open(redo)))
keys = [(r["prompt_id"], r["sample"]) for r in rows]
assert len(keys) == len(set(keys)), "a candidate appears twice after the merge"
open(out, "w").writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
print(f"{len(kept)} kept + {len(rows) - len(kept)} re-scored = {len(rows)}; invalid now {sum(1 for r in rows if r['invalid_reason'])}")
PY
done
checkpoint "train and val candidate scores, merged v3"
# 1. Arm datasets with the current combine (the hinge).
python -m civic.reward.combine --train-items "$S3/cand_full_train/items.jsonl" --val-items "$S3/cand_full_val/items.jsonl" \
  --policy "$S2/policy_trainval.jsonl" --prompts "$D2/prompts_cand.parquet" --objective readability \
  --constraint faithfulness=0.9 --constraint policy=0.98 --out-dir "$S3/arms" > /tmp/d3/combine.log 2>&1 \
  || { tail -30 /tmp/d3/combine.log; die "combine failed"; }
tail -60 /tmp/d3/combine.log
[ -s "$S3/arms/calibration.json" ] || die "no calibration.json"
checkpoint "arm datasets v3"

# 2. Upload and train every arm x seed in parallel.
for arm in ${ARMS//,/ }; do
  modal volume put --force civic-plain-outputs "$S3/arms/offline_grpo_$arm.jsonl" "/civic/data/offline_grpo_$arm.jsonl" 2>&1 | tail -1
done
# Eval prompts: val in both languages (the one-language hash agrees with the val split hash, so data v2's val is all
# es), test filtered by containment. Train rows are unchanged and unused here.
python -m civic.data.build_prompts --docs "$D2/civic_docs.parquet" --qa /tmp/d3/qa_all.jsonl --langs es,zh \
  --one-lang-splits train --out /tmp/d3/prompts_both.parquet 2>&1 | tail -3 || die "build_prompts failed"
python -m civic.data.containment --docs "$D2/civic_docs.parquet" --prompts /tmp/d3/prompts_both.parquet \
  --out-prompts "$S3/prompts_eval.parquet" --report "$S3/containment.json" 2>&1 | tail -3 || die "containment failed"
modal volume put --force civic-plain-outputs "$S3/prompts_eval.parquet" /civic/data/prompts_cand.parquet 2>&1 | tail -1
modal volume put --force civic-plain-outputs "$D2/civic_docs.parquet" /civic/data/civic_docs.parquet 2>&1 | tail -1
HASHES=$(for arm in ${ARMS//,/ }; do sha256sum "$S3/arms/offline_grpo_$arm.jsonl" | cut -d' ' -f1; done | paste -sd,)
timeout 120m modal run civic/modal_app.py::train_arms --arms "$ARMS" --hashes "$HASHES" --seeds "$SEEDS" --tag "$TAG" \
  2>&1 | tee "$S3/modal_train.txt" | grep -E "INFO|Error|error|Traceback|train_seconds" | tail -40
for run in ${RUNS//,/ }; do
  modal volume get --force civic-plain-outputs "/civic/runs/$run${TAG}_logs/train.log" "$S3/train_$run.txt" 2>&1 | tail -1
  tail -c 20000 "$S3/train_$run.txt" > /tmp/d3/t && mv /tmp/d3/t "$S3/train_$run.txt"
done
checkpoint "training v3"
for run in ${RUNS//,/ }; do
  modal volume ls civic-plain-outputs "/civic/runs/$run$TAG/engine" >/dev/null 2>&1 || die "no exported adapter for $run"
done

# 3. Generate val (model selection) and test from one vLLM server.
timeout 120m modal run civic/modal_app.py::generate_test --runs "$RUNS" --split val,test --samples 3 \
  --temperature 0.7 --tag "$TAG" 2>&1 | tee "$S3/modal_gen.txt" | grep -E "INFO|Error|error|Traceback" | tail -30
for split in val test; do
  mkdir -p "$G/$split"
  for name in base ${RUNS//,/ }; do
    modal volume get --force civic-plain-outputs "/civic/gen$TAG/$split/$name.jsonl" "$G/$split/$name.jsonl" 2>&1 | tail -1
    [ -s "$G/$split/$name.jsonl" ] || die "missing generations $split/$name"
  done
done
checkpoint "generations v3"

# 4. Probe the eval judge's provider, then score every run (faithfulness, readability) in parallel.
python - <<'PY' || die "eval judge probe failed"
import os, httpx
body = {"model": "openai/gpt-5.6-luna", "max_tokens": 8192, "messages": [{"role": "user", "content": "Reply OK."}],
        "provider": {"order": ["openai"], "allow_fallbacks": False}}
r = httpx.post("https://openrouter.ai/api/v1/chat/completions", json=body, timeout=60,
               headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"})
print("eval judge probe", r.status_code, r.json().get("provider"))
r.raise_for_status()
PY
score() {  # $1 split, $2 run name, $3 generations, $4 QA file
  timeout 150m python -m civic.eval.run_eval --generations "$3" --split "$1" --langs es,zh --qa "$4" \
    --docs "$D2/civic_docs.parquet" --out "$S3/score/$1/$2" "${READER[@]}" "${EVAL_JUDGE[@]}" --concurrency 8 \
    --max-invalid-share 0.5 > "/tmp/d3/score_$1_$2.log" 2>&1
  echo "score $1/$2 exit $?"; grep -v "HTTP Request" "/tmp/d3/score_$1_$2.log" | tail -3
}
# White Circle policy scores run beside them (base2 re-scores base).
pip install -q --index-url https://download.pytorch.org/whl/cpu torch 2>&1 | tail -1
pip install -q "whitecircle>=0.1.0,<0.3.0" "transformers==5.26.0" "ray==2.58.0" "openai==1.109.1" pydantic pyyaml httpx 2>&1 | tail -1
policy() {  # $1 split, $2 run name, $3 generations
  python -m civic.reward.policy_rows to-rows --generations "$3" --prompts "$S3/prompts_eval.parquet" \
    --out "/tmp/d3/rows_$1_$2.jsonl" \
  && timeout 120m python scripts/before_training/score_offline_grpo.py configs/civic/policy_score.yaml \
    --input "/tmp/d3/rows_$1_$2.jsonl" --output "/tmp/d3/scored_$1_$2.jsonl" > "/tmp/d3/policy_$1_$2.log" 2>&1 \
  && python -m civic.reward.policy_rows from-scored --scored "/tmp/d3/scored_$1_$2.jsonl" \
    --out "$S3/policy/$1/$2.jsonl"
  echo "policy $1/$2 exit $?"; grep -v "HTTP Request" "/tmp/d3/policy_$1_$2.log" | tail -2
}
mkdir -p "$S3/score/val" "$S3/score/test" "$S3/policy/val" "$S3/policy/test"
finalize() {  # $1 split, then run names
  local split=$1; shift; local args=()
  for name in "$@"; do args+=(--run "$name=$S3/score/$split/$name" --policy "$name=$S3/policy/$split/$name.jsonl"); done
  python -m civic.eval.finalize "${args[@]}" --baseline base --out "$S3/final/$split" > "/tmp/d3/final_$split.log" 2>&1 \
    || { tail -20 "/tmp/d3/final_$split.log"; die "finalize $split failed"; }
  tail -20 "/tmp/d3/final_$split.log"
}
# 4. Val: base and every adapter. The arm with the highest mean val primary metric over its two seeds is the one
# scored on test (pre-registered; test numbers are never read before this choice).
( for name in base ${RUNS//,/ }; do policy val "$name" "$G/val/$name.jsonl"; done ) > /tmp/d3/policy_val.log 2>&1 &
for name in base ${RUNS//,/ }; do score val "$name" "$G/val/$name.jsonl" "$D2/qa_train.jsonl" & done
wait
cat /tmp/d3/policy_val.log
finalize val base ${RUNS//,/ }
checkpoint "val scores and finalize v3"
ARM=$(python - "$S3/final/val/summary.csv" "$SEEDS" <<'PY'
import sys, pandas as pd
summary, seeds = pd.read_csv(sys.argv[1]), sys.argv[2].split(",")
overall = summary[(summary["target_lang"] == "all") & (summary["jurisdiction"] == "all")].set_index("model")
means = {arm: overall.loc[[f"{arm}-s{s}" for s in seeds], "primary_metric"].mean() for arm in ("fixed", "ptn", "lagrangian")}
print(max(means, key=means.get))
print(means, file=sys.stderr)
PY
) || die "arm selection failed"
echo "{\"selected_arm\": \"$ARM\", \"rule\": \"highest mean val primary metric over seeds $SEEDS\"}" | tee "$S3/selection.json"
checkpoint "arm selected on val: $ARM"
# 5. Test: base, its re-score base2 (noise floor) and the selected arm's seeds.
TEST_RUNS="base base2"; for seed in ${SEEDS//,/ }; do TEST_RUNS="$TEST_RUNS $ARM-s$seed"; done
( for name in $TEST_RUNS; do src=$name; [ "$name" = base2 ] && src=base; policy test "$name" "$G/test/$src.jsonl"; done ) \
  > /tmp/d3/policy_test.log 2>&1 &
for name in $TEST_RUNS; do src=$name; [ "$name" = base2 ] && src=base; score test "$name" "$G/test/$src.jsonl" "$D2/qa_eval.jsonl" & done
wait
cat /tmp/d3/policy_test.log
finalize test $TEST_RUNS
checkpoint "test scores and finalize v3"
ls -la "$S3" "$S3/final"/* 2>/dev/null
