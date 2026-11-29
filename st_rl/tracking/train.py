"""Train the nominal tracking policy (the first stage of the safety curriculum)

python -m st_rl.tracking.train --motion-file motion.npz
"""

import argparse
from pathlib import Path

from asl_rl import ENV_AXIS

from st_rl.common.training import add_common_args, run
from st_rl.tracking.env import TrackingConfig, TrackingEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    args = parser.parse_args()
    args.iterations = args.iterations or 30_000

    motion = Path(args.motion_file).stem
    env = TrackingEnv(
        TrackingConfig(
            motion_file=args.motion_file,
            num_envs=args.num_envs // args.num_gpus,
            adaptive_pool_axis=ENV_AXIS,
        )
    )
    run(env, args, f"{motion}-tracking", args.log_dir or f"logs/{motion}/tracking")


if __name__ == "__main__":
    main()
