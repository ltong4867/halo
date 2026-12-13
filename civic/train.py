"""Registers ``civic_rewrite`` and runs Halo's stock environmental GRPO script. From the repository root, with the
root on every Ray node's import path (the actors import the environment's modules):

    PYTHONPATH=$(pwd) torchrun --nproc_per_node=1 --master_port=<port> -m civic.train configs/civic/<arm>.yaml
"""

from civic.env.civic_env import ENVIRONMENT_NAME, CivicRewriteEnvironment
from halo.entrypoints.script import with_distributed_teardown
from halo.environments.registry import register_environment
from scripts.training.grpo.environmental import main

register_environment(ENVIRONMENT_NAME, lambda env_config: CivicRewriteEnvironment(**env_config))

if __name__ == "__main__":
    with_distributed_teardown(main)()
