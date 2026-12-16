"""Unit tests for MDP Value Iteration planning."""

import math

from src.environment import Action, DeliveryEnv, EnvConfig
from src.mdp import format_value_and_policy, policy_iteration, value_iteration


def test_value_iteration_converges_deterministic_and_stochastic() -> None:
    """Value Iteration must converge on both deterministic and stochastic maps."""
    for p_slip in (0.0, 0.20):
        env = DeliveryEnv(EnvConfig(p_slip=p_slip))
        res = value_iteration(env, gamma=0.90, theta=1e-4)

        assert res.converged is True
        assert res.iterations > 0
        assert res.state_updates > 0
        assert res.planning_time >= 0.0
        assert math.isclose(res.values[env.goal], 0.0, abs_tol=1e-12)
        assert env.goal not in res.policy


def test_policy_covers_all_non_terminal_traversable_states() -> None:
    """Every non-terminal traversable state must be assigned a valid Action."""
    env = DeliveryEnv(EnvConfig(p_slip=0.20))
    res = value_iteration(env)

    expected_states = {
        s for s in env.get_traversable_states() if not env.is_terminal(s)
    }
    assert set(res.policy.keys()) == expected_states
    assert all(isinstance(action, Action) for action in res.policy.values())


def test_deterministic_mdp_policy_reaches_goal() -> None:
    """Executing the deterministic Value Iteration policy from Start must reach Goal."""
    env = DeliveryEnv(EnvConfig(p_slip=0.0))
    res = value_iteration(env)

    state = env.reset()
    reached_goal = False
    for _ in range(env.config.max_steps):
        action = res.policy[state]
        state, _, terminated, truncated, _ = env.step(action)
        if terminated:
            reached_goal = True
            break
        if truncated:
            break

    assert reached_goal is True
    assert state == env.goal


def test_stochastic_mdp_values_lower_than_deterministic_near_hazard() -> None:
    """Stochastic slip risk should reduce expected values near Hazard cells."""
    det_env = DeliveryEnv(EnvConfig(p_slip=0.0))
    sto_env = DeliveryEnv(EnvConfig(p_slip=0.20))

    det_res = value_iteration(det_env)
    sto_res = value_iteration(sto_env)

    assert sto_res.values[sto_env.start] < det_res.values[det_env.start]


def test_value_iteration_is_deterministic_and_reproducible() -> None:
    """Running Value Iteration twice on the same environment yields identical results."""
    env = DeliveryEnv(EnvConfig(p_slip=0.20))
    res1 = value_iteration(env)
    res2 = value_iteration(env)

    assert res1.iterations == res2.iterations
    assert res1.state_updates == res2.state_updates
    assert res1.policy == res2.policy
    assert res1.values == res2.values
    assert "Greedy Policy:" in format_value_and_policy(env, res1)

def test_policy_iteration_matches_value_iteration_optimal_solution() -> None:
    """Policy Iteration must converge to the same optimal policy and values as Value Iteration."""
    for p_slip in (0.0, 0.20):
        env = DeliveryEnv(EnvConfig(p_slip=p_slip))
        vi_res = value_iteration(env, gamma=0.90, theta=1e-4)
        pi_res = policy_iteration(env, gamma=0.90, theta=1e-4)

        assert pi_res.converged is True
        assert pi_res.policy == vi_res.policy
        for s in env.get_traversable_states():
            assert math.isclose(pi_res.values[s], vi_res.values[s], abs_tol=1e-2)