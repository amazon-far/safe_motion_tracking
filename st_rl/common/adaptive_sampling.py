"""Adaptive reference-state-initialization start-frame sampling (BeyondMimic)."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class AdaptiveSampler:
    num_frames: int  # frames in the reference motion
    num_bins: int  # bins the motion is divided into
    kernel_size: int = 3  # non-causal smoothing window, in bins
    kernel_decay: float = 0.8  # exponential decay of the smoothing kernel
    # Guaranteed share of uniform sampling, mixed with the normalized failure
    # distribution: 1.0 is uniform sampling, 0.0 purely failure-driven.
    uniform_ratio: float = 1.0
    ema_alpha: float = 0.001  # EMA rate of the per-bin failure statistics
    # vmap axis over which failures are pooled (asl_rl.ENV_AXIS in training), so
    # every env samples from the same statistics. None keeps per-env statistics.
    pool_axis: str | None = None

    def init(self) -> jax.Array:
        """Zero failure statistics: sampling starts uniform."""
        return jnp.zeros(self.num_bins)

    def frame_bin(self, frame: jax.Array) -> jax.Array:
        return jnp.clip(frame * self.num_bins // self.num_frames, 0, self.num_bins - 1)

    def probabilities(self, failure_ema: jax.Array) -> jax.Array:
        # Non-causal smoothing: a bin is credited with the (decayed) failures of
        # the bins just after it
        kernel = self.kernel_decay ** jnp.arange(self.kernel_size)
        padded = jnp.concatenate(
            [failure_ema, jnp.full(self.kernel_size - 1, failure_ema[-1])]
        )
        smoothed = jnp.correlate(padded, kernel / kernel.sum(), mode="valid")
        total = smoothed.sum()
        uniform = jnp.full(self.num_bins, 1.0 / self.num_bins)
        adaptive = jnp.where(total > 0.0, smoothed / jnp.maximum(total, 1e-12), uniform)
        return (1.0 - self.uniform_ratio) * adaptive + self.uniform_ratio * uniform

    def sample(self, failure_ema: jax.Array, key: jax.Array) -> jax.Array:
        """Sample an episode start frame: a bin by difficulty, then uniformly in it."""
        bin_key, offset_key = jax.random.split(key)
        bin_idx = jax.random.categorical(
            bin_key, jnp.log(self.probabilities(failure_ema))
        )
        offset = jax.random.uniform(offset_key)
        frame = (bin_idx + offset) / self.num_bins * (self.num_frames - 1)
        return frame.astype(jnp.int32)

    def update(
        self, failure_ema: jax.Array, frame: jax.Array, failed: jax.Array
    ) -> jax.Array:
        """Decay the statistics one step and credit a failure to its frame's bin."""
        fail = jax.nn.one_hot(self.frame_bin(frame), self.num_bins) * failed
        if self.pool_axis is not None:
            fail = jax.lax.psum(fail, self.pool_axis)
        return (1.0 - self.ema_alpha) * failure_ema + self.ema_alpha * fail
