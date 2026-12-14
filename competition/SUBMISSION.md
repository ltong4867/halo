# Submission

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Best-use tracks: modal, openrouter, white-circle
- Team lead: @ltong4867
- Branch of the public fork that holds the final code: ft-gemma

## What changed and why

Gemma 4 26B-A4B rewrites English US government pages (federal, Maryland, Howard County) as plain Spanish and
Simplified Chinese. A reward for readability alone teaches a model to drop the hard parts, so each rewrite gets three
scores: faithfulness (a fixed reader answers the page's question-answer pairs from the rewrite alone), a White Circle
checklist of seven failure modes, and an LLM judge's plain-language checklist. The first two are constraints, the
third the objective. Three ways of combining them build three Halo offline GRPO datasets from the same base-model
candidates, and each trains a LoRA adapter. The headline arm was chosen on validation before test was scored.
Everything is in `civic/` and `configs/civic/`; Halo itself is unchanged.

## Result

No measurable gain. On held-out test, the primary metric (readability counted only where faithfulness is at least
0.90 and the checklist at least 0.98) is 0.1564 for the base model and 0.1574 for the lagrangian adapter, seed 42.
The difference, +0.0010, has a 95% interval of [-0.0144, 0.0163] over pages. The same arm's seed 43 scores 0.1522,
and re-scoring base's identical rewrites gives 0.1471. Conditions: 208 test prompts from 104 pages, three samples
each at temperature 0.7 from vLLM on one B200. Reader gpt-4.1-mini-2025-04-14, judge gpt-5.6-luna, White Circle
checklist. The manifest's `points` give each language and jurisdiction.

## How to reproduce

```bash
bash civic/train_arm.sh lagrangian 42
```

One B200; about 7 minutes after the 52 GB model download. It writes under `$TMPDIR/civic`. To score a model:

```bash
bash civic/eval/score_model.sh lagrangian-s42 notindependentwhoisthat/civic-plain-gemma4-26b-a4b-lagrangian-s42 0
```

It needs `OPENAI_API_KEY` and `WHITECIRCLE_API_KEY`. The checklist's policy IDs belong to our White Circle account:
set `CIVIC_POLICY_CONFIG` to a copy holding the IDs that `halo run create-whitecircle-policies` prints for
`civic/policies/checklist.json`.

## What it builds on

- Safe RLHF (arXiv:2310.12773): constraints as Lagrangian terms.
- Constrained GRPO (arXiv:2602.05863): advantages normalized per reward term.
- NeMo RL's multi-reward GDPO mode: per-component normalization.
- Halo offline GRPO, White Circle checklist policies, google/gemma-4-26B-A4B-it.

## Limits

One epoch at learning rate 5e-5 moved the model too little to measure. A pre-registered second run (three epochs at
2e-4, seed 42) moved it more, traded faithfulness for readability, and failed its validation bar: +0.0140
[-0.0140, 0.0421] against base, so its test rewrites were never scored. There are two seeds per arm, and the arms are
not ranked. Evaluation used different scorers than training, because the OpenRouter credit ran out. A single LLM judge
scored readability, with no human evaluation, and it scored identical rewrites differently on re-scoring. The
multipliers were calibrated on Spanish validation groups only. Online GRPO with a PID multiplier, and Hindi, were
planned but not run.

## Acknowledgment

- Rules read and accepted by: @ltong4867, 2026-12-13
