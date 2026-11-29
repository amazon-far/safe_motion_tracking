import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import pytest

from st_rl.common import g1
from st_rl.common.adaptive_sampling import AdaptiveSampler
from st_rl.common.motion import motion_from_qpos
from st_rl.safe_tracking import proximity, scenes

HAS_CUDA = any(d.platform == "gpu" for d in jax.devices())


@pytest.fixture(scope="module")
def motion_file(tmp_path_factory):
    """A short synthetic motion: the home pose with swaying joints and root."""
    model = mujoco.MjModel.from_xml_path(str(g1.SCENE_XML))
    t = np.arange(200)[:, None] / 50.0
    q = np.tile(model.keyframe("home").qpos, (200, 1))
    q[:, 7:] += 0.2 * np.sin(2 * np.pi * 0.5 * t)
    q[:, 0] += 0.3 * t[:, 0]
    yaw = 0.2 * np.sin(t[:, 0])
    q[:, 3:7] = np.column_stack([np.cos(yaw / 2), 0 * yaw, 0 * yaw, np.sin(yaw / 2)])
    arrays = motion_from_qpos(model, mujoco.MjData(model), q)
    path = tmp_path_factory.mktemp("motion") / "motion.npz"
    np.savez(path, **arrays)
    return str(path)


def test_sampler_uniform_share():
    sampler = AdaptiveSampler(num_frames=500, num_bins=10, uniform_ratio=0.5)
    for scale in (1e-3, 1.0, 1e3):  # the share holds however large pooled counts grow
        probs = sampler.probabilities(jnp.zeros(10).at[5].set(scale))
        assert float(probs.min()) == pytest.approx(0.05)
        assert float(probs.sum()) == pytest.approx(1.0)
    uniform = AdaptiveSampler(num_frames=500, num_bins=10)
    assert jnp.allclose(uniform.probabilities(jnp.zeros(10).at[5].set(1.0)), 0.1)


def test_sampler_pools_over_env_axis():
    from asl_rl import ENV_AXIS

    sampler = AdaptiveSampler(num_frames=500, num_bins=10, pool_axis=ENV_AXIS)
    frames = jnp.array([250, 250, 50, 400])  # bins 5, 5, 1, 8
    failed = jnp.array([True, True, True, False])
    ema = jax.vmap(sampler.update, axis_name=ENV_AXIS)(
        jnp.zeros((4, 10)), frames, failed
    )
    expected = sampler.ema_alpha * jnp.zeros(10).at[5].set(2).at[1].set(1)
    assert jnp.allclose(ema, expected[None], atol=1e-9)


def test_scene_encoding_matches_training_encoding():
    """A static sphere scene gives the same observation in training and evaluation."""
    key = jax.random.PRNGKey(0)
    k1, k2, k3 = jax.random.split(key, 3)
    sphere_pos = jax.random.normal(k1, (10, 3))
    sphere_vel = jax.random.normal(k2, (10, 3))
    future = sphere_pos[None] + 0.1 * jax.random.normal(k3, (2, 10, 3))
    radii = jnp.full(10, 0.1)
    centers = jnp.array([[0.5, 0.0, 0.2], [-0.4, 0.6, 0.0], [0.0, -0.5, 0.5]])
    obstacle_radii = jnp.array([0.2, 0.3, 0.25])
    train = proximity.encode_spheres(
        sphere_pos, sphere_vel, radii, future,
        centers, jnp.zeros_like(centers), obstacle_radii, jnp.ones(3, bool),
        alpha=2.0, softmin_k=10.0,
    )  # fmt: skip
    scene = scenes.Scene(centers, obstacle_radii, jnp.zeros(4))
    identity = jnp.array([1.0, 0.0, 0.0, 0.0])
    evaluate = scenes.encode(
        "spheres", scene, sphere_pos, sphere_vel, radii, identity, future, 2.0, 10.0
    )
    assert train.shape == (proximity.observation_dim(10, 2),)
    assert jnp.allclose(train, evaluate, atol=1e-5)


def test_empty_scene_encodes_to_zero():
    pos = jnp.zeros((10, 3))
    obs = proximity.encode_spheres(
        pos, pos, jnp.full(10, 0.1), pos[None],
        jnp.zeros((3, 3)), jnp.zeros((3, 3)), jnp.ones(3), jnp.zeros(3, bool),
        alpha=2.0, softmin_k=10.0,
    )  # fmt: skip
    assert jnp.all(obs == 0.0)


def test_motion_velocities_match_positions(motion_file):
    with np.load(motion_file) as m:
        dt = 1.0 / float(m["fps"][0])
        fd = np.gradient(m["body_pos_w"], dt, axis=0)[1:-1]
        assert np.abs(fd - m["body_lin_vel_w"][1:-1]).max() < 0.02


@pytest.mark.skipif(not HAS_CUDA, reason="MuJoCo Warp needs a CUDA device")
def test_tracking_env_step(motion_file):
    from st_rl.tracking.env import TrackingConfig, TrackingEnv

    env = TrackingEnv(TrackingConfig(motion_file=motion_file))
    obs, state = jax.jit(env.reset)(jax.random.PRNGKey(0))
    assert obs.actor.shape == (154,) and obs.critic.shape == (286,)
    obs, state, reward, *_ = jax.jit(env.step)(
        jax.random.PRNGKey(1), state, jnp.zeros(env.action_dim)
    )
    assert bool(jnp.isfinite(obs.actor).all()) and bool(jnp.isfinite(reward))


@pytest.mark.skipif(not HAS_CUDA, reason="MuJoCo Warp needs a CUDA device")
@pytest.mark.parametrize("stage", ["penalty", "termination"])
def test_safe_tracking_env_step(motion_file, stage):
    from st_rl.safe_tracking.env import SafeTrackingConfig, SafeTrackingEnv

    env = SafeTrackingEnv(SafeTrackingConfig(motion_file=motion_file, stage=stage))
    obs, state = jax.jit(env.reset)(jax.random.PRNGKey(0))
    assert obs.actor.shape == (224,) and obs.critic.shape == (356,)
    obs, state, reward, _, _, info = jax.jit(env.step)(
        jax.random.PRNGKey(1), state, jnp.zeros(env.action_dim)
    )
    assert bool(jnp.isfinite(obs.actor).all()) and bool(jnp.isfinite(reward))
    assert ("termination/safety" in info) == (stage == "termination")


@pytest.mark.skipif(not HAS_CUDA, reason="MuJoCo Warp needs a CUDA device")
def test_recovery_env_step(motion_file):
    from st_rl.recovery.env import RecoveryConfig, RecoveryEnv

    env = RecoveryEnv(RecoveryConfig(motion_file=motion_file))
    obs, state = jax.jit(env.reset)(jax.random.PRNGKey(0))
    obs, *_ = jax.jit(env.step)(jax.random.PRNGKey(1), state, jnp.zeros(env.action_dim))
    assert obs.actor.shape == (154,) and bool(jnp.isfinite(obs.actor).all())


@pytest.mark.skipif(not HAS_CUDA, reason="MuJoCo Warp needs a CUDA device")
def test_padded_nominal_checkpoint_is_the_nominal_policy(motion_file, tmp_path):
    from asl_rl import OnPolicyRunner
    from asl_rl.normalizer import normalize_obs

    from st_rl.common.training import ppo_config
    from st_rl.safe_tracking.env import SafeTrackingConfig, SafeTrackingEnv
    from st_rl.safe_tracking.train import load_checkpoint
    from st_rl.tracking.env import TrackingConfig, TrackingEnv

    nominal_env = TrackingEnv(TrackingConfig(motion_file=motion_file, num_envs=8))
    nominal = OnPolicyRunner(nominal_env, ppo_config(8, 1, 0), log_dir=tmp_path)
    nominal.learn(1)
    env = SafeTrackingEnv(SafeTrackingConfig(motion_file=motion_file))
    runner = OnPolicyRunner(env, ppo_config(8, 1, 0))
    load_checkpoint(runner, str(tmp_path / "model_1.pkl"))
    assert runner.current_learning_iteration == 1

    def act(r, o):
        o = normalize_obs(r.normalizer_state, o)
        action, value = r.network.apply(
            {"params": r.train_state.params}, o.actor, o.critic
        )[:2]
        return action.mean(), value

    obs, _ = jax.jit(env.reset)(jax.random.PRNGKey(0))
    perturbed = obs._replace(
        actor=obs.actor.at[154:].set(0.7), critic=obs.critic.at[286:].set(0.7)
    )
    base = obs._replace(actor=obs.actor[:154], critic=obs.critic[:286])
    for o in (obs, perturbed):
        for x, y in zip(act(runner, o), act(nominal, base)):
            assert jnp.allclose(x, y, atol=1e-5)
