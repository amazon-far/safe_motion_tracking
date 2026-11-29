"""Train a safety stage, starting from the previous stage's checkpoint

    python -m st_rl.safe_tracking.train --motion-file motion.npz --stage penalty \\
        --checkpoint logs/motion/tracking/model_30000.pkl
    python -m st_rl.safe_tracking.train --motion-file motion.npz --stage termination \\
        --checkpoint logs/motion/penalty/model_50000.pkl
"""

import argparse
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
from asl_rl import ENV_AXIS, OnPolicyRunner

from st_rl.common.training import add_common_args, run
from st_rl.safe_tracking.env import STAGES, SafeTrackingConfig, SafeTrackingEnv

ITERATIONS = {"penalty": 20_000, "termination": 20_000}


def load_checkpoint(runner: OnPolicyRunner, path: str) -> None:
    """Resume a safe checkpoint, or start from a nominal tracking checkpoint.

    A nominal checkpoint lacks the safety block at the end of both observations.
    Zero-padding the input kernels (and the normalizer, with unit variance)
    makes the network compute exactly the nominal policy and value; the
    optimizer restarts because its moments have the old shapes.
    """
    with open(path, "rb") as f:
        ckpt = pickle.load(f)
    norm = runner.normalizer_state
    if ckpt["normalizer"]["mean"]["actor"].shape == norm.mean.actor.shape:
        runner.load(path)
        return

    def pad(source, target, value=0.0):
        source = jnp.asarray(source)
        rows = target.shape[0] - source.shape[0]
        widths = [(0, rows)] + [(0, 0)] * (source.ndim - 1)
        return jnp.pad(source, widths, constant_values=value) if rows else source

    params = jax.tree.map(pad, ckpt["params"], runner.train_state.params)
    runner.train_state = runner.train_state.replace(params=params)
    mean, var = ckpt["normalizer"]["mean"], ckpt["normalizer"]["var"]
    runner.normalizer_state = norm._replace(
        mean=norm.mean._replace(
            actor=pad(mean["actor"], norm.mean.actor),
            critic=pad(mean["critic"], norm.mean.critic),
        ),
        var=norm.var._replace(
            actor=pad(var["actor"], norm.var.actor, 1.0),
            critic=pad(var["critic"], norm.var.critic, 1.0),
        ),
        count=jnp.asarray(ckpt["normalizer"]["count"]),
    )
    runner.current_learning_iteration = ckpt["iter"]
    runner.key = jax.random.fold_in(runner.key, ckpt["iter"])
    print(f"Started from nominal checkpoint {path} (iteration {ckpt['iter']})")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--stage", choices=STAGES, required=True)
    add_common_args(parser)
    args = parser.parse_args()
    args.iterations = args.iterations or ITERATIONS[args.stage]

    motion = Path(args.motion_file).stem
    env = SafeTrackingEnv(
        SafeTrackingConfig(
            motion_file=args.motion_file,
            stage=args.stage,
            num_envs=args.num_envs // args.num_gpus,
            adaptive_pool_axis=ENV_AXIS,
        )
    )
    log_dir = args.log_dir or f"logs/{motion}/{args.stage}"
    run(env, args, f"{motion}-{args.stage}", log_dir, load=load_checkpoint)


if __name__ == "__main__":
    main()
