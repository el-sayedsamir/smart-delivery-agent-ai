"""Model-based Markov Decision Process (MDP) planning via Value Iteration.

Uses synchronous Bellman optimality updates with known transition probabilities
P(s' | s, a) and rewards R(s, s') provided by DeliveryEnv.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Optional

from src.environment import ACTION_ARROWS, Action, DeliveryEnv, State


@dataclass(frozen=True)
class MDPResult:
    """Container for MDP planning outputs and computational metrics."""

    algorithm: str
    values: Dict[State, float]
    policy: Dict[State, Action]
    iterations: int
    state_updates: int
    converged: bool
    planning_time: float


def _expected_action_value(
    env: DeliveryEnv,
    state: State,
    action: Action,
    values: Dict[State, float],
    gamma: float,
) -> float:
    """Compute Q(s, a) = sum_{s'} P(s' | s, a) * [R(s, s') + gamma * V(s')]."""
    dist = env.get_transition_distribution(state, action)
    total = 0.0
    for next_state, prob in dist.items():
        reward = env.get_reward(state, next_state)
        next_val = 0.0 if env.is_terminal(next_state) else values[next_state]
        total += prob * (reward + gamma * next_val)
    return total


def extract_greedy_policy(
    env: DeliveryEnv,
    values: Dict[State, float],
    gamma: float = 0.90,
) -> Dict[State, Action]:
    """Extract deterministic greedy policy from a Value Function.

    Goal is terminal and has no outgoing action in the returned policy.
    Ties are broken deterministically by Action enum order (UP, DOWN, LEFT, RIGHT).
    """
    policy: Dict[State, Action] = {}
    for state in env.get_traversable_states():
        if env.is_terminal(state):
            continue

        best_action: Optional[Action] = None
        best_q = float("-inf")
        for action in env.actions:
            q_val = _expected_action_value(env, state, action, values, gamma)
            if q_val > best_q + 1e-12:
                best_q = q_val
                best_action = action

        assert best_action is not None
        policy[state] = best_action

    return policy


def value_iteration(
    env: DeliveryEnv,
    gamma: float = 0.90,
    theta: float = 1e-4,
    max_iterations: int = 1000,
) -> MDPResult:
    """Solve the delivery MDP using synchronous Value Iteration.

    Args:
        env: DeliveryEnv instance providing transition and reward models.
        gamma: Discount factor in [0, 1).
        theta: Convergence threshold on max absolute value change.
        max_iterations: Safety cap on Bellman backup sweeps.

    Returns:
        MDPResult containing converged Value Function, greedy policy,
        iteration count, state update count, and planning time.
    """
    if not (0.0 <= gamma < 1.0):
        raise ValueError(f"gamma must be in [0, 1), got {gamma}.")
    if theta <= 0.0:
        raise ValueError(f"theta must be positive, got {theta}.")

    start_time = time.perf_counter()

    traversable = env.get_traversable_states()
    non_terminal = [s for s in traversable if not env.is_terminal(s)]
    values: Dict[State, float] = {s: 0.0 for s in traversable}

    iterations = 0
    state_updates = 0
    converged = False

    for iteration in range(1, max_iterations + 1):
        new_values: Dict[State, float] = {env.goal: 0.0}
        max_delta = 0.0

        for state in non_terminal:
            best_q = max(
                _expected_action_value(env, state, action, values, gamma)
                for action in env.actions
            )
            new_values[state] = best_q
            state_updates += 1

            delta = abs(best_q - values[state])
            if delta > max_delta:
                max_delta = delta

        values = new_values
        iterations = iteration

        if max_delta < theta:
            converged = True
            break

    policy = extract_greedy_policy(env, values, gamma=gamma)
    planning_time = time.perf_counter() - start_time

    return MDPResult(
        algorithm="Value Iteration",
        values=values,
        policy=policy,
        iterations=iterations,
        state_updates=state_updates,
        converged=converged,
        planning_time=planning_time,
    )

def policy_iteration(
    env: DeliveryEnv,
    gamma: float = 0.90,
    theta: float = 1e-4,
    max_iterations: int = 1000,
    eval_max_iterations: int = 1000,
) -> MDPResult:
    """Solve the delivery MDP using exact Policy Iteration.

    Alternates between iterative policy evaluation and greedy policy improvement
    until the policy stabilizes.
    """
    if not (0.0 <= gamma < 1.0):
        raise ValueError(f"gamma must be in [0, 1), got {gamma}.")
    if theta <= 0.0:
        raise ValueError(f"theta must be positive, got {theta}.")

    start_time = time.perf_counter()

    traversable = env.get_traversable_states()
    non_terminal = [s for s in traversable if not env.is_terminal(s)]
    values: Dict[State, float] = {s: 0.0 for s in traversable}
    policy: Dict[State, Action] = {s: Action.UP for s in non_terminal}

    iterations = 0
    state_updates = 0
    converged = False

    for iteration in range(1, max_iterations + 1):
        # 1. Iterative Policy Evaluation
        for _ in range(eval_max_iterations):
            new_values: Dict[State, float] = {env.goal: 0.0}
            max_delta = 0.0
            for state in non_terminal:
                v_new = _expected_action_value(env, state, policy[state], values, gamma)
                new_values[state] = v_new
                state_updates += 1
                delta = abs(v_new - values[state])
                if delta > max_delta:
                    max_delta = delta
            values = new_values
            if max_delta < theta:
                break

        # 2. Policy Improvement
        new_policy = extract_greedy_policy(env, values, gamma=gamma)
        iterations = iteration

        if new_policy == policy:
            converged = True
            break
        policy = new_policy

    planning_time = time.perf_counter() - start_time

    return MDPResult(
        algorithm="Policy Iteration",
        values=values,
        policy=policy,
        iterations=iterations,
        state_updates=state_updates,
        converged=converged,
        planning_time=planning_time,
    )

def format_value_and_policy(env: DeliveryEnv, result: MDPResult) -> str:
    """Format Value Function and Policy arrows as readable text grids."""
    val_lines = ["Value Function:"]
    pol_lines = ["Greedy Policy:"]

    for r in range(env.rows):
        v_row = []
        p_row = []
        for c in range(env.cols):
            s = (r, c)
            if env.is_obstacle(s):
                v_row.append("  #### ")
                p_row.append(" # ")
            elif env.is_terminal(s):
                v_row.append(f"{result.values[s]:6.2f} ")
                p_row.append(" G ")
            else:
                v_row.append(f"{result.values[s]:6.2f} ")
                p_row.append(f" {ACTION_ARROWS[result.policy[s]]} ")
        val_lines.append("".join(v_row))
        pol_lines.append("".join(p_row))

    return "\n".join(val_lines + [""] + pol_lines)