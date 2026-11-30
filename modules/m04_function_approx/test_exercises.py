import gymnasium as gym
import numpy as np

from rlcore import load_exercise

ex = load_exercise(__file__)


def test_tilecoder_shape_and_range():
    c = ex.TileCoder(8, 10, [0, 0], [1, 1])
    assert c.n_features == 8 * 11 * 11
    rng = np.random.default_rng(0)
    for _ in range(200):
        t = c.active_tiles(rng.uniform(-0.5, 1.5, 2))  # also outside the box
        assert t.shape == (8,)
        assert np.all((t >= 0) & (t < c.n_features))
        # one tile per tiling, in its own block
        assert np.all(t // c.tiles_per_tiling == np.arange(8))


def test_tilecoder_generalisation():
    c = ex.TileCoder(8, 10, [0, 0], [1, 1])
    a = set(c.active_tiles([0.50, 0.50]))
    near = set(c.active_tiles([0.51, 0.50]))
    far = set(c.active_tiles([0.90, 0.10]))
    assert len(a & near) >= 6, "nearby points should share most tiles"
    assert len(a & far) == 0, "distant points should share none"
    assert a == set(c.active_tiles([0.50, 0.50])), "must be deterministic"


def test_tilecoder_resolution_finer_than_a_tile():
    # with n tilings the effective resolution is tile_width / n: points 1/n of a tile apart differ somewhere
    c = ex.TileCoder(8, 4, [0.0], [1.0])
    xs = np.linspace(0.0, 1.0, 33)
    codes = {tuple(c.active_tiles([x])) for x in xs}
    assert len(codes) >= 30


def test_linear_q():
    q = ex.LinearQ(10, 2)
    act = np.array([1, 4, 7])
    assert q.value(act, 0) == 0.0
    q.update(act, 1, target=3.0, alpha=0.1)
    np.testing.assert_allclose(q.w[1, act], 0.1 * 3.0)
    assert abs(q.value(act, 1) - 0.9) < 1e-12
    np.testing.assert_allclose(q.values(act), [0.0, 0.9])
    assert q.w[0].sum() == 0.0


def test_mountain_car_solved():
    env = gym.make("MountainCar-v0", max_episode_steps=1000)
    c = ex.TileCoder(8, 8, env.observation_space.low, env.observation_space.high)
    _, steps = ex.semi_gradient_sarsa(env, c, 150, 0.5 / 8, 1.0, 0.0, np.random.default_rng(0))
    assert len(steps) == 150
    assert steps[:5].mean() > 300, "early episodes should be long"
    assert steps[-10:].mean() < 200, "after 150 episodes it should reach the flag well within 200 steps"


def test_baird_diverges():
    h = ex.baird_off_policy_td(1000, 0.01, 0.99, np.random.default_rng(0))
    assert h.shape == (1001, 8)
    np.testing.assert_allclose(h[0], [1, 1, 1, 1, 1, 1, 10, 1])
    assert np.linalg.norm(h[-1]) > 10 * np.linalg.norm(h[0])
