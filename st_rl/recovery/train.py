"""Train the stand-recovery policy used on the robot before and after a motion

python -m st_rl.recovery.train --motion-file motion.npz
"""

import argparse
from pathlib import Path

from st_rl.common.training import add_common_args, run
from st_rl.recovery.env import RecoveryConfig, RecoveryEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    args = parser.parse_args()
    args.iterations = args.iterations or 30_000

    motion = Path(args.motion_file).stem
    env = RecoveryEnv(
        RecoveryConfig(
            motion_file=args.motion_file, num_envs=args.num_envs // args.num_gpus
        )
    )
    run(env, args, f"{motion}-recovery", args.log_dir or f"logs/{motion}/recovery")


if __name__ == "__main__":
    main()
