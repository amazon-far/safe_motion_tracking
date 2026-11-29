"""PPO settings and the training entry point shared by all tasks"""

import argparse
import dataclasses

from asl_rl import OnPolicyRunner, PPOConfig
from asl_rl.wandb_utils import Logger

WANDB_PROJECT = "safe-tracking"


def ppo_config(num_envs: int, num_gpus: int, seed: int) -> PPOConfig:
    """mjlab's G1 tracking PPO settings."""
    return PPOConfig(
        num_envs=num_envs,
        num_steps_per_env=24,
        update_epochs=5,
        num_minibatches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        desired_kl=0.01,
        max_grad_norm=1.0,
        gamma=0.99,
        lam=0.95,
        clip_param=0.2,
        entropy_coef=0.005,
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        actor_hidden_dims=(512, 256, 128),
        critic_hidden_dims=(512, 256, 128),
        activation="elu",
        init_std=1.0,
        obs_normalization=True,
        save_interval=500,
        seed=seed,
        num_devices=num_gpus,
    )


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--motion-file", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, help="Resume from this checkpoint")
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--num-envs", type=int, default=4096, help="Total, all GPUs")
    parser.add_argument("--num-gpus", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-dir", type=str)


def run(env, args, name: str, log_dir: str, load=OnPolicyRunner.load) -> None:
    """Train ``env``, logging to Weights & Biases (set WANDB_MODE=offline or
    disabled to keep a run local). ``load(runner, path)`` restores --checkpoint."""
    cfg = ppo_config(args.num_envs, args.num_gpus, args.seed)
    logger = Logger(project=WANDB_PROJECT, cfg=cfg, name=name)
    logger.run.config.update({"env": dataclasses.asdict(env.cfg)})
    runner = OnPolicyRunner(env, cfg, log_dir=log_dir, logger=logger)
    if args.checkpoint:
        load(runner, args.checkpoint)
    runner.learn(args.iterations)
    logger.finish()
