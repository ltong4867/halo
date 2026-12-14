#!/usr/bin/env bash
# Stage 3d: val and test scoring (reader and judge on OpenAI), arm selection on val, test finalize.
# Ran as ops/task.sh in a GitHub Actions job (commit 322937dc of the private ops branch) from the ft-gemma checkout,
# with the API keys as repository secrets and OPS set to the directory that receives ops/out. Kept verbatim below.
# Task: stage 3d. Stage 3c's scoring also ran out of OpenRouter credit, so the reader (gpt-4.1-mini) and the eval judge
# (gpt-5.6-luna) are called on OpenAI directly. Val: sample 0 of each prompt, base and the six adapters (White Circle
# scores reused from 3b). Test: base, the base2 re-score and the val-selected arm's two seeds, three samples each.
set -uo pipefail
D2="$OPS/out/data2"; S3="$OPS/out/stage3"; G="$S3/gen"
mkdir -p /tmp/d3
SEEDS=42,43
RUNS=fixed-s42,fixed-s43,ptn-s42,ptn-s43,lagrangian-s42,lagrangian-s43
READER=(--api openai --reader-model gpt-4.1-mini-2025-04-14 --reader-provider openai)
EVAL_JUDGE=(--judge-model gpt-5.6-luna --judge-provider openai)
curl -sSL https://github.com/gitleaks/gitleaks/releases/download/v8.28.0/gitleaks_8.28.0_linux_x64.tar.gz | tar -xz -C /tmp/d3 gitleaks
checkpoint() {
  /tmp/d3/gitleaks dir "$OPS/out" --redact --no-banner >/dev/null 2>&1 || { echo "gitleaks flagged outputs; not pushing"; return; }
  (cd "$OPS/.." && git add -f ops/out && git commit -qm "civic-run stage: $1" \
    && for i in 1 2 3 4; do git pull -q --rebase && git push -q && break; sleep $((i * 5)); done) || true
}
die() { echo "STOP: $1"; checkpoint "stopped: $1"; exit 1; }
export PYTHONPATH="$PWD"
pip install -q --index-url https://download.pytorch.org/whl/cpu torch 2>&1 | tail -1
pip install -q "whitecircle>=0.1.0,<0.3.0" "transformers==5.26.0" "ray==2.58.0" "openai==1.109.1" pydantic pyyaml httpx 2>&1 | tail -1
# Stage 3c's failed scores are kept for the record under score_3c/ (stage 3b's are under score_3b/ and policy_3b/).
[ -d "$S3/score_3c" ] || mv "$S3/score" "$S3/score_3c"
rm -rf "$S3/policy" "$S3/final"
mkdir -p "$S3/score/val" "$S3/score/test" "$S3/policy/val" "$S3/policy/test" "$G/val1"
for name in base ${RUNS//,/ }; do
  python -c 'import json,sys; rows=[r for r in map(json.loads, open(sys.argv[1])) if r["sample"] == 0]; open(sys.argv[2], "w").writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows); print(sys.argv[2], len(rows))' \
    "$G/val/$name.jsonl" "$G/val1/$name.jsonl"
done
python - <<'PY' || die "OpenAI probe failed"
import os, httpx
h = {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"}
for body in ({"model": "gpt-5.6-luna", "max_completion_tokens": 8192},
             {"model": "gpt-4.1-mini-2025-04-14", "max_completion_tokens": 64, "temperature": 0}):
    body["messages"] = [{"role": "user", "content": "Reply OK."}]
    r = httpx.post("https://api.openai.com/v1/chat/completions", json=body, headers=h, timeout=90)
    print("probe", body["model"], r.status_code)
    r.raise_for_status()
PY
score() {  # $1 split, $2 run name, $3 generations, $4 QA file
  timeout 150m python -m civic.eval.run_eval --generations "$3" --split "$1" --langs es,zh --qa "$4" \
    --docs "$D2/civic_docs.parquet" --out "$S3/score/$1/$2" "${READER[@]}" "${EVAL_JUDGE[@]}" --concurrency 8 \
    --max-invalid-share 0.5 > "/tmp/d3/score_$1_$2.log" 2>&1
  echo "score $1/$2 exit $?"; grep -v "HTTP Request" "/tmp/d3/score_$1_$2.log" | tail -3
}
policy() {  # $1 split, $2 run name, $3 generations
  python -m civic.reward.policy_rows to-rows --generations "$3" --prompts "$S3/prompts_eval.parquet" \
    --out "/tmp/d3/rows_$1_$2.jsonl" \
  && timeout 120m python scripts/before_training/score_offline_grpo.py configs/civic/policy_score.yaml \
    --input "/tmp/d3/rows_$1_$2.jsonl" --output "/tmp/d3/scored_$1_$2.jsonl" > "/tmp/d3/policy_$1_$2.log" 2>&1 \
  && python -m civic.reward.policy_rows from-scored --scored "/tmp/d3/scored_$1_$2.jsonl" \
    --out "$S3/policy/$1/$2.jsonl"
  echo "policy $1/$2 exit $?"; grep -v "HTTP Request" "/tmp/d3/policy_$1_$2.log" | tail -2
}
finalize() {  # $1 split, then run names
  local split=$1; shift; local args=()
  for name in "$@"; do args+=(--run "$name=$S3/score/$split/$name" --policy "$name=$S3/policy/$split/$name.jsonl"); done
  python -m civic.eval.finalize "${args[@]}" --baseline base --out "$S3/final/$split" > "/tmp/d3/final_$split.log" 2>&1 \
    || { tail -20 "/tmp/d3/final_$split.log"; die "finalize $split failed"; }
  tail -20 "/tmp/d3/final_$split.log"
}
pair_score() {  # $1 split, $2 QA file, then "name=generations" pairs, three at a time
  local split=$1 qa=$2; shift 2; local pids=()
  for pair in "$@"; do
    score "$split" "${pair%%=*}" "${pair#*=}" "$qa" & pids+=($!)
    [ ${#pids[@]} = 3 ] && { wait "${pids[@]}"; pids=(); }
  done
  [ ${#pids[@]} = 0 ] || wait "${pids[@]}"
}
# 1. Val: sample 0 of each prompt for base and every adapter. Stage 3b's White Circle val scores are complete, so
# their sample-0 rows are reused.
for name in base ${RUNS//,/ }; do
  python -c 'import json,sys; rows=[r for r in map(json.loads, open(sys.argv[1])) if r["sample"] == 0]; assert all(r["policy"] is not None for r in rows); open(sys.argv[2], "w").writelines(json.dumps(r) + "\n" for r in rows); print(sys.argv[2], len(rows))' \
    "$S3/policy_3b/val/$name.jsonl" "$S3/policy/val/$name.jsonl" || die "stage 3b policy val/$name unusable"
done
pairs=(); for name in base ${RUNS//,/ }; do pairs+=("$name=$G/val1/$name.jsonl"); done
pair_score val "$D2/qa_train.jsonl" "${pairs[@]}"
finalize val base ${RUNS//,/ }
checkpoint "val scores and finalize v3d"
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
checkpoint "arm selected on val (v3d): $ARM"
# 2. Test: base, its re-score base2 (noise floor) and the selected arm's seeds, all three samples.
TEST_RUNS="base base2"; for seed in ${SEEDS//,/ }; do TEST_RUNS="$TEST_RUNS $ARM-s$seed"; done
( for name in $TEST_RUNS; do src=$name; [ "$name" = base2 ] && src=base; policy test "$name" "$G/test/$src.jsonl"; done ) \
  > /tmp/d3/policy_test.log 2>&1 &
PP=$!
pairs=(); for name in $TEST_RUNS; do src=$name; [ "$name" = base2 ] && src=base; pairs+=("$name=$G/test/$src.jsonl"); done
pair_score test "$D2/qa_eval.jsonl" "${pairs[@]}"
wait $PP
cat /tmp/d3/policy_test.log
finalize test $TEST_RUNS
checkpoint "test scores and finalize v3d"
ls -la "$S3/final"/* 2>/dev/null
