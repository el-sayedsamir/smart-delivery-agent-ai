"""Unit tests for the DeliveryEnv Gridworld environment."""

import math
import pytest

from src.environment import Action, CellType, DeliveryEnv, EnvConfig


def test_transition_probabilities_sum_to_one() -> None:
    """Every valid (state, action) transition distribution must sum to 1."""
    env = DeliveryEnv(EnvConfig(p_slip=0.20))
    for state in env.get_traversable_states():
        for action in env.actions:
            dist = env.get_transition_distribution(state, action)
            assert math.isclose(sum(dist.values()), 1.0, rel_tol=1e-9, abs_tol=1e-9)
            assert all(p > 0.0 for p in dist.values())


def test_deterministic_mode_has_no_slip() -> None:
    """With p_slip=0, movement must always produce the intended outcome."""
    env = DeliveryEnv(EnvConfig(p_slip=0.0))
    dist = env.get_transition_distribution((0, 0), Action.RIGHT)
    assert dist == {(0, 1): 1.0}


def test_boundary_and_obstacle_collisions_stay_in_place() -> None:
    """Hitting a boundary or obstacle must leave the agent in its current cell."""
    env = DeliveryEnv(EnvConfig(p_slip=0.0))
    # Boundary collision: UP from (0, 0)
    assert env.get_transition_distribution((0, 0), Action.UP) == {(0, 0): 1.0}
    # Obstacle collision: DOWN from (0, 0) hits obstacle at (1, 0)
    assert env.get_transition_distribution((0, 0), Action.DOWN) == {(0, 0): 1.0}


def test_reward_and_cost_semantics() -> None:
    """Verify Normal, Traffic, Hazard, and Goal costs and rewards."""
    env = DeliveryEnv(EnvConfig(p_slip=0.0))

    # Normal entry: (0, 0) -> (0, 1)
    assert env.get_step_cost((0, 0), (0, 1)) == 1.0
    assert env.get_reward((0, 0), (0, 1)) == -1.0

    # Traffic entry: (0, 2) -> (0, 3)
    assert env.cell_type((0, 3)) == CellType.TRAFFIC
    assert env.get_step_cost((0, 2), (0, 3)) == 5.0
    assert env.get_reward((0, 2), (0, 3)) == -5.0

    # Hazard entry: (1, 2) -> (1, 3)
    assert env.cell_type((1, 3)) == CellType.HAZARD
    assert env.get_step_cost((1, 2), (1, 3)) == 20.0
    assert env.get_reward((1, 2), (1, 3)) == -20.0

    # Goal entry: (3, 4) -> (4, 4)
    assert env.cell_type((4, 4)) == CellType.GOAL
    assert env.get_step_cost((3, 4), (4, 4)) == 1.0
    assert env.get_reward((3, 4), (4, 4)) == 100.0


def test_hazard_penalty_not_repeated_on_stay_in_place() -> None:
    """Staying inside a Hazard cell after a collision must incur -1, not -20."""
    # Custom 1x2 map where (0, 1) is Hazard and moving RIGHT hits boundary
    layout = (
        "S!",
        ".G",
    )
    env = DeliveryEnv(EnvConfig(grid_layout=layout, p_slip=0.0))
    env.reset()

    # Step 1: Enter Hazard (0, 0) -> (0, 1)
    state, reward, terminated, truncated, info = env.step(Action.RIGHT)
    assert state == (0, 1)
    assert reward == -20.0
    assert info["entered_hazard"] is True
    assert not terminated and not truncated

    # Step 2: Collide with right boundary while on Hazard (0, 1) -> (0, 1)
    state, reward, terminated, truncated, info = env.step(Action.RIGHT)
    assert state == (0, 1)
    assert reward == -1.0
    assert info["entered_hazard"] is False


def test_goal_is_terminal() -> None:
    """Reaching Goal must terminate the episode and yield 0 reward if stepped again."""
    layout = ("SG",)
    env = DeliveryEnv(EnvConfig(grid_layout=layout, p_slip=0.0))
    env.reset()

    state, reward, terminated, truncated, _ = env.step(Action.RIGHT)
    assert state == (0, 1)
    assert reward == 100.0
    assert terminated is True
    assert truncated is False

    # Further step from terminal state should not move or give reward again
    state2, reward2, terminated2, _, _ = env.step(Action.LEFT)
    assert state2 == (0, 1)
    assert reward2 == 0.0
    assert terminated2 is True


def test_reproducibility_with_fixed_seed() -> None:
    """Same seed and action sequence must produce identical stochastic trajectories."""
    actions = [Action.RIGHT, Action.RIGHT, Action.DOWN, Action.DOWN, Action.RIGHT] * 5

    env1 = DeliveryEnv(EnvConfig(p_slip=0.20, seed=123))
    env2 = DeliveryEnv(EnvConfig(p_slip=0.20, seed=123))

    env1.reset(seed=123)
    env2.reset(seed=123)

    traj1 = [env1.step(a)[:4] for a in actions]
    traj2 = [env2.step(a)[:4] for a in actions]

    assert traj1 == traj2