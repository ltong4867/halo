"""The arm configs carry the readability rubric of configs/civic/readability_{es,zh}.txt verbatim, share every reward
term but arm_veto's gate, and keep the contract's GPU-port plan."""

import re
from pathlib import Path

import pytest
import yaml

CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "civic"
ARMS = ("arm_fixed", "arm_pid", "arm_ptn", "arm_veto")
LANGUAGES = ("es", "zh")
REQUIREMENTS_PER_LANGUAGE = 5
# (vLLM port, weight-sync group port, torchrun port) per arm, as the contract's hardware table assigns them.
PORTS = {
    "arm_pid": (8000, 51216, 29500),
    "arm_ptn": (8001, 51217, 29501),
    "arm_fixed": (8002, 51218, 29502),
    "arm_veto": (8003, 51219, 29503),
}


def rubric_lines(language: str) -> list[str]:
    """The eval harness's reading: one requirement per non-blank line, ``#`` lines are comments, list markers off."""
    lines = (CONFIGS / f"readability_{language}.txt").read_text(encoding="utf-8").splitlines()
    kept = [line.strip() for line in lines if line.strip() and not line.strip().startswith("#")]
    return [re.sub(r"^(?:[-*•]|\d+[.)])\s*", "", line) for line in kept]


def load_arm(arm: str) -> dict:
    return yaml.safe_load((CONFIGS / f"{arm}.yaml").read_text(encoding="utf-8"))


def term(config: dict, name: str) -> dict:
    return next(term for term in config["rewards"] if term.get("name", term["source"]) == name)


@pytest.mark.parametrize("language", LANGUAGES)
def test_each_rubric_holds_five_requirements(language):
    assert len(rubric_lines(language)) == REQUIREMENTS_PER_LANGUAGE


@pytest.mark.parametrize("arm", ARMS)
def test_the_readability_judge_carries_both_rubrics_verbatim(arm):
    requirements = term(load_arm(arm), "readability")["requirements"]
    by_language = {language: [] for language in LANGUAGES}
    for requirement in requirements:
        lines = requirement["description"].split("\n")
        assert [line.split(": ", 1)[0] for line in lines] == list(LANGUAGES)
        for line in lines:
            language, text = line.split(": ", 1)
            by_language[language].append(text)
    assert by_language == {language: rubric_lines(language) for language in LANGUAGES}


def test_every_arm_shares_the_three_reward_terms():
    fixed = load_arm("arm_fixed")["rewards"]
    for arm in ARMS:
        rewards = load_arm(arm)["rewards"]
        assert rewards[:3] == fixed
    assert [term.get("name", term["source"]) for term in fixed] == ["environment", "readability", "policy"]
    assert all(term["weight"] == 1.0 for term in fixed)
    assert [term["name"] for term in load_arm("arm_veto")["rewards"][3:]] == ["factual_veto"]


@pytest.mark.parametrize("arm", ARMS)
def test_each_arm_uses_its_own_ports_and_output(arm):
    config = load_arm(arm)
    vllm, group, torchrun = PORTS[arm]
    assert config["rollout_server_configs"] == [{"url": f"http://localhost:{vllm}", "group_port": group}]
    assert f"--master_port={torchrun}" in (CONFIGS / f"{arm}.yaml").read_text(encoding="utf-8")
    assert config["output_dir"] == f"checkpoints/civic-{arm}"


def test_only_the_controller_arms_carry_the_controller_and_differ_in_gains():
    pid, ptn = load_arm("arm_pid")["constraint_controller"], load_arm("arm_ptn")["constraint_controller"]
    assert (pid["kp"], pid["ki"], pid["kd"]) == (0.5, 0.05, 0.0)
    assert (ptn["kp"], ptn["ki"], ptn["kd"], ptn["lambda_init"]) == (0.0, 0.0, 0.0, 1.0)
    assert {key: value for key, value in pid.items() if key not in ("kp", "ki")} == {
        key: value for key, value in ptn.items() if key not in ("kp", "ki")
    }
    assert "constraint_controller" not in load_arm("arm_fixed") and "constraint_controller" not in load_arm("arm_veto")
