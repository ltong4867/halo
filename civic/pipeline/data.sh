#!/usr/bin/env bash
# Data build v2: QA pairs, prompts, base-model candidates and their scores, policy scores, arm datasets.
# Ran as ops/task.sh in a GitHub Actions job (commit 4c2d4fa9 of the private ops branch) from the ft-gemma checkout,
# with the API keys as repository secrets and OPS set to the directory that receives ops/out. Kept verbatim below.
# Task: data build v2 on a smaller page set (train 240, val 60, all test pages). QA pairs (train variant for
# train/val, reworded eval variant for test), closed-book filter, prompts, 4 Gemma candidates per train/val prompt
# (one language per page), faithfulness + readability + White Circle policy scores, the three arm datasets and the
# test containment filter. Every stage is checkpointed (gitleaks first) to this branch.
set -uo pipefail
OUT="$OPS/out/data2"; CAND="$OPS/out/cand2"; S2="$OPS/out/stage2"; mkdir -p "$OUT" "$CAND" "$S2" /tmp/d2
TEACHER=(--teacher-model anthropic/claude-sonnet-5.5 --provider anthropic)
READER=(--reader-model qwen/qwen3-30b-a3b-instruct-2507 --reader-provider nebius)
JUDGE=(--judge-model anthropic/claude-haiku-5.5 --judge-provider anthropic)
POLICY_MODEL=google/gemma-4-26b-a4b-it
curl -sSL https://github.com/gitleaks/gitleaks/releases/download/v8.28.0/gitleaks_8.28.0_linux_x64.tar.gz | tar -xz -C /tmp/d2 gitleaks
checkpoint() {
  /tmp/d2/gitleaks dir "$OPS/out" --redact --no-banner >/dev/null 2>&1 || { echo "gitleaks flagged outputs; not pushing"; return; }
  (cd "$OPS/.." && git add -f ops/out && git commit -qm "civic-run stage: $1" \
    && for i in 1 2 3 4; do git pull -q --rebase && git push -q && break; sleep $((i * 5)); done) || true
}
retry_qa() {  # $1 variant, $2 docs table, $3 out
  for attempt in 1 2 3 4; do
    python -m civic.data.qa_gen --docs "$2" --variant "$1" "${TEACHER[@]}" --out "$3" --concurrency 8 \
      2>&1 | grep -v " progress \|HTTP Request" | tail -4 | tee /tmp/d2/qa.log
    grep -q "docs_failed=0 " /tmp/d2/qa.log && break
  done
}

python - "$OPS/data/selected.parquet" "$OUT" <<'PY'
import hashlib, sys, pandas as pd
docs, out = pd.read_parquet(sys.argv[1]), sys.argv[2]
key = docs["doc_id"].map(lambda d: hashlib.sha1(("subset:" + d).encode()).hexdigest())
docs = docs.assign(_k=key).sort_values("_k")
keep = pd.concat([docs[docs["split"] == "train"].head(240), docs[docs["split"] == "val"].head(60), docs[docs["split"] == "test"]])
keep = keep.drop(columns="_k").sort_values("doc_id")
keep.to_parquet(f"{out}/civic_docs.parquet", index=False)
keep[keep["split"] != "test"].to_parquet(f"{out}/docs_trainval.parquet", index=False)
keep[keep["split"] == "test"].to_parquet(f"{out}/docs_test.parquet", index=False)
print(keep.groupby(["split", "jurisdiction"]).size().to_dict())
PY
retry_qa train "$OUT/docs_trainval.parquet" "$OUT/qa_train_raw.jsonl"
retry_qa eval "$OUT/docs_test.parquet" "$OUT/qa_eval_raw.jsonl"
checkpoint "qa raw v2"
for variant in train eval; do
  python -m civic.reward.closed_book --qa "$OUT/qa_${variant}_raw.jsonl" --docs "$OUT/civic_docs.parquet" \
    --out "$OUT/qa_${variant}.jsonl" "${READER[@]}" 2>&1 | grep -v "HTTP Request" | tail -4
done
cat "$OUT/qa_train.jsonl" "$OUT/qa_eval.jsonl" > /tmp/d2/qa_all.jsonl
python -m civic.data.build_prompts --docs "$OUT/civic_docs.parquet" --qa /tmp/d2/qa_all.jsonl --langs es,zh \
  --one-lang-splits train,val --out "$OUT/prompts_cand.parquet" 2>&1 | tail -3
python - "$OUT" <<'PY' | tee "$OUT/summary.json"
import json, sys, pandas as pd
out = sys.argv[1]
docs = pd.read_parquet(f"{out}/civic_docs.parquet").set_index("doc_id")
summary = {}
for name in ("qa_train_raw", "qa_train", "qa_eval_raw", "qa_eval"):
    qa = pd.read_json(f"{out}/{name}.jsonl", lines=True)
    qa["split"] = qa["doc_id"].map(docs["split"])
    summary[name] = {"pairs": len(qa), "docs_by_split": qa.groupby("split")["doc_id"].nunique().to_dict()}
p = pd.read_parquet(f"{out}/prompts_cand.parquet")
summary["prompts"] = {f"{k[0]}/{k[1]}": int(v) for k, v in p.groupby(["split", "target_lang"]).size().items()}
print(json.dumps(summary, indent=1))
PY
checkpoint "qa kept and prompts v2"

python - <<'PY' | tee "$CAND/gemma_provider.json"
import json, os, httpx
h = {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"}
eps = httpx.get("https://openrouter.ai/api/v1/models/google/gemma-4-26b-a4b-it/endpoints", headers=h, timeout=30).json()
endpoints = (eps.get("data") or {}).get("endpoints", [])
rank = {"bf16": 0, "fp16": 0, "fp8": 1}
report = []
for e in sorted(endpoints, key=lambda e: rank.get(str(e.get("quantization")).lower(), 2)):
    name = e.get("provider_name")
    body = {"model": "google/gemma-4-26b-a4b-it", "temperature": 1.0, "max_tokens": 64, "reasoning": {"enabled": False},
            "messages": [{"role": "user", "content": "Say hola in one word."}],
            "provider": {"order": [name], "allow_fallbacks": False, "require_parameters": True}}
    r = httpx.post("https://openrouter.ai/api/v1/chat/completions", headers=h, json=body, timeout=60)
    b = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
    ch = (b.get("choices") or [{}])[0]
    ok = r.status_code == 200 and isinstance((ch.get("message") or {}).get("content"), str) and ch.get("finish_reason") == "stop"
    report.append({"provider": name, "served": b.get("provider"), "status": r.status_code, "ok": ok, "quant": e.get("quantization")})
chosen = next((x["served"] for x in report if x["ok"]), None)
print(json.dumps({"endpoints": report, "chosen": chosen, "chosen_quant": next((x["quant"] for x in report if x["ok"]), None)}))
PY
GEMMA_PROVIDER=$(python -c "import json;print(json.load(open('$CAND/gemma_provider.json'))['chosen'] or '')")
[ -z "$GEMMA_PROVIDER" ] && { echo "no Gemma provider passed the probe"; checkpoint "gemma probe failed"; exit 1; }
for split in train val; do
  timeout 60m python -m civic.eval.generate --prompts "$OUT/prompts_cand.parquet" --docs "$OUT/civic_docs.parquet" \
    --split "$split" --out "$CAND/gen_${split}.jsonl" --backend openrouter --provider "$GEMMA_PROVIDER" \
    --model "$POLICY_MODEL" --temperature 1.0 --samples 4 --concurrency 32 2>&1 | grep -v "HTTP Request" | tail -4
done
checkpoint "candidates v2"
for split in train val; do
  timeout 80m python -m civic.eval.run_eval --generations "$CAND/gen_${split}.jsonl" --split "$split" --langs es,zh \
    --qa "$OUT/qa_train.jsonl" --docs "$OUT/civic_docs.parquet" --out "$CAND/score_${split}" "${READER[@]}" "${JUDGE[@]}" \
    --concurrency 16 --max-invalid-share 0.5 2>&1 | grep -v "HTTP Request" | tail -6
done
checkpoint "faithfulness and readability scores v2"

pip install -q --index-url https://download.pytorch.org/whl/cpu torch 2>&1 | tail -1
pip install -q "whitecircle>=0.1.0,<0.3.0" "transformers==5.26.0" "ray==2.58.0" "openai==1.109.1" pydantic pyyaml httpx 2>&1 | tail -1
export PYTHONPATH="$PWD"
python -m civic.reward.policy_rows to-rows --generations "$CAND/gen_train.jsonl" "$CAND/gen_val.jsonl" \
  --prompts "$OUT/prompts_cand.parquet" --out /tmp/d2/policy_rows.jsonl
timeout 60m python scripts/before_training/score_offline_grpo.py configs/civic/policy_score.yaml \
  --input /tmp/d2/policy_rows.jsonl --output /tmp/d2/policy_scored.jsonl 2>&1 | grep -v "HTTP Request" | tail -6
python -m civic.reward.policy_rows from-scored --scored /tmp/d2/policy_scored.jsonl --out "$S2/policy_trainval.jsonl"
python -m civic.reward.combine --train-items "$CAND/score_train/items.jsonl" --val-items "$CAND/score_val/items.jsonl" \
  --policy "$S2/policy_trainval.jsonl" --prompts "$OUT/prompts_cand.parquet" --objective readability \
  --constraint faithfulness=0.9 --constraint policy=0.98 --out-dir "$S2" 2>&1 | tail -20
python -m civic.data.containment --docs "$OUT/civic_docs.parquet" --prompts "$OUT/prompts_cand.parquet" \
  --out-prompts "$S2/prompts_eval.parquet" --report "$S2/containment.json" 2>&1 | tail -3
checkpoint "policy scores, arm datasets, containment v2"
ls -la "$OUT" "$CAND" "$S2"
