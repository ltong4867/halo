"""Modal entry points for the civic arms on one GPU: base-model download, offline-GRPO LoRA training, adapter export
and test-split generation with vLLM. The repo is mounted at /workspace and a volume holds everything under outputs/."""

import hashlib
import logging
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import modal
from huggingface_hub import snapshot_download

logger = logging.getLogger(__name__)

REPO = "/workspace"
OUTPUTS = f"{REPO}/outputs"
BASE_MODEL = "google/gemma-4-26B-A4B-it"
CHAT_TEMPLATE = "jinja-templates/gemma4/gemma4-chat.jinja"
GPU = "B200"
VLLM_PORT = 8000
SERVER_START_TIMEOUT_S = 1800
IGNORE = [".git", "outputs", "ops", "**/__pycache__", "agent-docs/assets", "human-docs", "**/*.parquet"]

app = modal.App("civic-plain")
volume = modal.Volume.from_name("civic-plain-outputs", create_if_missing=True, version=2)
hf_secret = modal.Secret.from_local_environ(["HF_TOKEN"])
ENV = {"HF_HOME": f"{OUTPUTS}/hf", "PYTHONPATH": REPO, "HALO_DATA_ROOT": OUTPUTS, "PYTHONUNBUFFERED": "1"}
REPO_ROOT = Path(__file__).resolve().parents[1]
train_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.1")
    .entrypoint([])
    .env(ENV)
    .add_local_dir(REPO_ROOT, REPO, ignore=IGNORE)
)
serve_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1")
    .entrypoint([])
    .run_commands(
        "python -m pip install --no-cache-dir pandas pyarrow httpx || uv pip install --system pandas pyarrow httpx"
    )
    .env(ENV)
    .add_local_dir(REPO_ROOT, REPO, ignore=IGNORE)
)


def _run_logged(cmd: list[str], log_path: Path) -> int:
    """Runs `cmd` from the repo root, streaming its output to stdout and `log_path`; returns the exit code."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("+ %s", " ".join(cmd))
    with (
        log_path.open("w") as log,
        subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc,
    ):
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
        return proc.wait()


@app.function(image=train_image, volumes={OUTPUTS: volume}, secrets=[hf_secret], timeout=3600, memory=16384)
def download() -> str:
    """Puts the base checkpoint in the volume's HF cache; returns its snapshot path."""
    path = snapshot_download(BASE_MODEL)
    volume.commit()
    return path


@app.function(image=train_image, gpu=GPU, volumes={OUTPUTS: volume}, secrets=[hf_secret], timeout=4 * 3600)
def train(config: str, overrides: list[str], dataset: str, dataset_sha256: str | None) -> dict:
    """Runs one offline-GRPO config, then exports its last `checkpoint-N` adapter for vLLM into `<output_dir>/engine`;
    logs go to `<output_dir>_logs`, since Halo refuses a non-empty output_dir. Raises when the dataset's hash differs
    from `dataset_sha256` (a stale file in the volume), when training fails or when it saved no checkpoint. The
    export's exit code is returned, not raised, so a trained adapter whose export fails stays usable through a merge."""
    volume.reload()
    data = Path(REPO) / dataset
    digest = hashlib.sha256(data.read_bytes()).hexdigest()
    if dataset_sha256 is not None and digest != dataset_sha256:
        raise ValueError(f"{dataset} has sha256 {digest}, expected {dataset_sha256}: upload the dataset again")
    output_dir = next(o.split("=", 1)[1] for o in overrides if o.startswith("--output_dir="))
    log_dir = Path(REPO) / f"{output_dir}_logs"
    start = time.time()
    code = _run_logged([sys.executable, "scripts/training/grpo/offline.py", config, *overrides], log_dir / "train.log")
    seconds = time.time() - start
    volume.commit()
    if code:
        raise RuntimeError(f"training exited with {code}; see {output_dir}_logs/train.log in the volume")
    checkpoints = sorted(
        (Path(REPO) / output_dir).glob("checkpoint-*"), key=lambda path: int(path.name.rsplit("-", 1)[1])
    )
    if not checkpoints:
        raise RuntimeError(f"training saved no checkpoint under {output_dir}: set save_strategy to steps")
    adapter = str(checkpoints[-1].relative_to(REPO))
    # Halo refuses a vllm export of a Gemma 4 adapter on decode speed alone (adapter sync); the directory it writes
    # does not depend on the backend, so the sglang export is the one vLLM loads for an offline eval.
    export = [
        sys.executable, "scripts/after_training/export_engine_adapter.py",
        "--adapter_dir", adapter, "--output_dir", f"{output_dir}/engine", "--rollout_backend", "sglang",
    ]  # fmt: skip
    export_code = _run_logged(export, log_dir / "export.log")
    volume.commit()
    return {"train_seconds": seconds, "dataset_sha256": digest, "adapter": adapter, "export_exit_code": export_code}


def _wait_for_server(proc: subprocess.Popen) -> None:
    deadline = time.time() + SERVER_START_TIMEOUT_S
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"vllm serve exited with {proc.returncode} before it was ready")
        try:
            with urllib.request.urlopen(f"http://localhost:{VLLM_PORT}/health", timeout=5):
                return
        except OSError:
            time.sleep(10)
    raise TimeoutError(f"vllm serve was not ready after {SERVER_START_TIMEOUT_S} s")


@app.function(image=serve_image, gpu=GPU, volumes={OUTPUTS: volume}, secrets=[hf_secret], timeout=3 * 3600)
def generate(
    adapters: dict[str, str],
    prompts: str,
    docs: str,
    split: str,
    out_dir: str,
    limit: int = 0,
    samples: int = 1,
    temperature: float = 0.0,
) -> dict:
    """Serves the base model with `adapters` (name -> engine adapter dir) and writes `samples` completions at
    `temperature` per prompt of each split in `split` (comma-separated) for the base and every adapter to
    `out_dir/<split>/<name>.jsonl`. Returns each generator's exit code; raises after the last generator when any of
    them failed."""
    volume.reload()
    serve = [
        "vllm", "serve", BASE_MODEL, "--served-model-name", "base", "--chat-template", CHAT_TEMPLATE,
        "--max-model-len", "8192", "--port", str(VLLM_PORT), "--gpu-memory-utilization", "0.9",
    ]  # fmt: skip
    if adapters:
        serve += ["--enable-lora", "--max-lora-rank", "64", "--max-loras", str(len(adapters)), "--lora-modules"]
        serve += [f"{name}={REPO}/{path}" for name, path in adapters.items()]
    log_dir = Path(REPO) / out_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / "vllm.log").open("w") as server_log:
        server = subprocess.Popen(serve, cwd=REPO, stdout=server_log, stderr=subprocess.STDOUT)
        try:
            _wait_for_server(server)
            codes = {}
            for one_split in split.split(","):
                for name in ["base", *adapters]:
                    cmd = [
                        sys.executable, "-m", "civic.eval.generate", "--prompts", prompts, "--docs", docs,
                        "--split", one_split, "--out", f"{out_dir}/{one_split}/{name}.jsonl", "--backend", "vllm",
                        "--base-url", f"http://localhost:{VLLM_PORT}/v1", "--model", name,
                        "--temperature", str(temperature), "--samples", str(samples), "--concurrency", "64",
                        "--limit", str(limit),
                    ]  # fmt: skip
                    codes[f"{one_split}/{name}"] = _run_logged(cmd, log_dir / f"{one_split}_{name}.log")
                    volume.commit()
        finally:
            server.terminate()
            server.wait(timeout=120)
    volume.commit()
    failed = {name: code for name, code in codes.items() if code}
    if failed:
        raise RuntimeError(f"generators failed {failed}; see {out_dir}/<name>.log in the volume")
    return codes


@app.local_entrypoint()
def smoke(steps: int = 3, learning_rate: float = 0.0, limit: int = 2) -> None:
    """Download, a few training steps on the fixed arm's dataset (at `learning_rate` when set), export, and `limit`
    greedy test generations from base and the adapter, all under a fresh `outputs/civic/smoke/<unix time>`
    directory. Raises when the export fails."""
    logging.basicConfig(level=logging.INFO)
    logger.info("snapshot: %s", download.remote())
    smoke_dir = f"outputs/civic/smoke/{int(time.time())}"
    logger.info("smoke dir: %s", smoke_dir)
    result = train.remote(
        "configs/civic/offline_fixed.yaml",
        [f"--max_steps={steps}", f"--output_dir={smoke_dir}/fixed"]
        + ([f"--learning_rate={learning_rate}"] if learning_rate > 0 else []),
        "outputs/civic/data/offline_grpo_fixed.jsonl",
        None,
    )
    logger.info("train: %s", result)
    if result["export_exit_code"]:
        raise RuntimeError(f"adapter export failed; see {smoke_dir}/fixed_logs/export.log in the volume")
    adapters = {"smoke": f"{smoke_dir}/fixed/engine"}
    logger.info(
        "generate: %s",
        generate.remote(
            adapters,
            "outputs/civic/data/prompts_cand.parquet",
            "outputs/civic/data/civic_docs.parquet",
            "test",
            f"{smoke_dir}/gen",
            limit,
        ),
    )


@app.local_entrypoint()
def train_arms(arms: str, hashes: str, seeds: str = "42", tag: str = "", variant: str = "") -> None:
    """Trains every arm in `arms` with every seed in `seeds` (both comma-separated) in parallel, on
    `configs/civic/offline_<arm><variant>.yaml` into `outputs/civic/runs/<arm><variant>-s<seed><tag>`; `hashes` gives
    each arm's dataset sha256."""
    logging.basicConfig(level=logging.INFO)
    names = arms.split(",")
    expected = dict(zip(names, hashes.split(","), strict=True))
    calls = {
        f"{arm}{variant}-s{seed}": train.spawn(
            f"configs/civic/offline_{arm}{variant}.yaml",
            [f"--output_dir=outputs/civic/runs/{arm}{variant}-s{seed}{tag}", f"--seed={seed}"],
            f"outputs/civic/data/offline_grpo_{arm}.jsonl",
            expected[arm],
        )
        for arm in names
        for seed in seeds.split(",")
    }
    for run, call in calls.items():
        logger.info("%s: %s", run, call.get())


@app.local_entrypoint()
def generate_test(
    runs: str = "", split: str = "test", samples: int = 3, temperature: float = 0.7, limit: int = 0, tag: str = ""
) -> None:
    """`samples` completions per prompt of each split in `split` (comma-separated) at `temperature` from the base model
    and each trained run's adapter (`outputs/civic/runs/<run><tag>/engine`, a run named `<arm>-s<seed>`), into
    `outputs/civic/gen<tag>/<split>/<name>.jsonl`. Retrained adapters need a new `tag`: the generator resumes a file
    by model name, so an old directory would keep the previous adapters' completions."""
    logging.basicConfig(level=logging.INFO)
    adapters = {run: f"outputs/civic/runs/{run}{tag}/engine" for run in runs.split(",") if run}
    logger.info(
        "%s",
        generate.remote(
            adapters,
            "outputs/civic/data/prompts_cand.parquet",
            "outputs/civic/data/civic_docs.parquet",
            split,
            f"outputs/civic/gen{tag}",
            limit,
            samples,
            temperature,
        ),
    )
