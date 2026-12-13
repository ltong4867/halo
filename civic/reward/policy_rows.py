"""Moves candidates through Halo's offline scorer for the White Circle term: `to-rows` writes one scorer row per
candidate (prompt, one completion, prompt_id, sample), `from-scored` reads the scorer's output back as policy scores."""

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def write_rows(generations: list[Path], prompts: Path, out: Path) -> int:
    """One row per non-empty candidate; returns the row count."""
    messages = pd.read_parquet(prompts).set_index("prompt_id")["messages"]
    gens = pd.concat([pd.read_json(p, lines=True) for p in generations], ignore_index=True)
    gens = gens[gens["completion"].fillna("").str.strip() != ""]
    with out.open("w") as handle:
        for row in gens.itertuples(index=False):
            record = {
                "prompt_id": row.prompt_id,
                "sample": int(row.sample),
                "prompt": [dict(m) for m in messages[row.prompt_id]],
                "completions": [[{"role": "assistant", "content": row.completion}]],
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return len(gens)


def read_scored(scored: Path, out: Path) -> int:
    """Writes prompt_id, sample, policy for every candidate the scorer kept; raises on a row whose single reward is
    missing. A candidate the scorer dropped is absent, so the combiner treats it as unscored."""
    rows = []
    with scored.open() as handle:
        for line in handle:
            row = json.loads(line)
            if len(row["rewards"]) != 1:
                raise ValueError(f"{row['prompt_id']}/{row['sample']}: expected one reward, got {row['rewards']}")
            rows.append({"prompt_id": row["prompt_id"], "sample": row["sample"], "policy": float(row["rewards"][0])})
    pd.DataFrame(rows, columns=["prompt_id", "sample", "policy"]).to_json(out, orient="records", lines=True)
    return len(rows)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    to_rows = sub.add_parser("to-rows")
    to_rows.add_argument("--generations", type=Path, nargs="+", required=True)
    to_rows.add_argument("--prompts", type=Path, required=True)
    to_rows.add_argument("--out", type=Path, required=True)
    from_scored = sub.add_parser("from-scored")
    from_scored.add_argument("--scored", type=Path, required=True)
    from_scored.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "to-rows":
        logger.info("wrote %d scorer rows", write_rows(args.generations, args.prompts, args.out))
    else:
        logger.info("wrote %d policy scores", read_scored(args.scored, args.out))


if __name__ == "__main__":
    main()
