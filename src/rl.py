"""Model-free Reinforcement Learning algorithms: Q-Learning and SARSA.

Agents learn strictly through interaction with DeliveryEnv (reset/step)
without accessing the environment's transition probability table.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional

import numpy as np

from src.environment import Action, DeliveryEnv, State


@dataclass(frozen=True)
class RLConfig:
    """Hyperparameters for tabular Q-Learning and SARSA training."""

    alpha: float = 0.10
    gamma: float = 0.90
    episodes: int = 2000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    decay_type: Literal["exponential", "linear"] = "exponential"
    seed: int = 42


@dataclass(frozen=True)
class RLResult:
    """Container for RL training logs, learned Q-table, and greedy policy."""

    algorithm: str
    q_table: Dict[State, np.ndarray]
    values: Dict[State, float]
    policy: Dict[State, Action]
    episode_rewards: List[float]
    episode_steps: List[int]
    episode_success: List[bool]
    episode_hazard_entries: List[int]
    episode_epsilons: List[float]
    training_time: float
    config: RLConfig


def compute_epsilon(episode: int, config: RLConfig) -> float:
    """Compute exploration rate epsilon for a 0-indexed episode."""
    if config.episodes <= 1:
        return config.epsilon_end

    progress = episode / (config.episodes - 1)
    if config.decay_type == "linear":
        eps = config.epsilon_start - progress * (
            config.epsilon_start - config.epsilon_end
        )
        return float(max(config.epsilon_end, eps))

    # Exponential decay from epsilon_start to epsilon_end across training
    ratio = config.epsilon_end / config.epsilon_start
    eps = config.epsilon_start * (ratio**progress)
    return float(max(config.epsilon_end, eps))


def select_epsilon_greedy_action(
    q_values: np.ndarray,
    epsilon: float,
    rng: np.random.Generator,
) -> Action:
    """Select an action using epsilon-greedy exploration with deterministic tie-breaking."""
    if epsilon > 0.0 and float(rng.random()) < epsilon:
        return Action(int(rng.integers(0, len(q_values))))
    return Action(int(np.argmax(q_values)))


def extract_greedy_policy_from_q(
    env: DeliveryEnv,
    q_table: Dict[State, np.ndarray],
) -> Dict[State, Action]:
    """Extract deterministic greedy policy (epsilon = 0) from learned Q-table."""
    policy: Dict[State, Action] = {}
    for state in env.get_traversable_states():
        if env.is_terminal(state):
            continue
        policy[state] = Action(int(np.argmax(q_table[state])))
    return policy


def extract_values_from_q(
    env: DeliveryEnv,
    q_table: Dict[State, np.ndarray],
) -> Dict[State, float]:
    """Compute V(s) = max_a Q(s, a) for non-terminal states and 0.0 for Goal."""
    values: Dict[State, float] = {}
    for state in env.get_traversable_states():
        if env.is_terminal(state):
            values[state] = 0.0
        else:
            values[state] = float(np.max(q_table[state]))
    return values


def _init_q_table(env: DeliveryEnv) -> Dict[State, np.ndarray]:
    """Initialize Q(s, a) = 0.0 for all traversable states and actions."""
    n_actions = len(env.actions)
    return {
        state: np.zeros(n_actions, dtype=np.float64)
        for state in env.get_traversable_states()
    }


def q_learning(
    env: DeliveryEnv,
    config: Optional[RLConfig] = None,
) -> RLResult:
    """Train a model-free off-policy Q-Learning agent via environment interaction."""
    cfg = config or RLConfig()
    start_time = time.perf_counter()

    rng = np.random.default_rng(cfg.seed)
    q_table = _init_q_table(env)

    episode_rewards: List[float] = []
    episode_steps: List[int] = []
    episode_success: List[bool] = []
    episode_hazard_entries: List[int] = []
    episode_epsilons: List[float] = []

    for ep in range(cfg.episodes):
        ep_seed = int(rng.integers(0, 2**31 - 1))
        state = env.reset(seed=ep_seed)
        epsilon = compute_epsilon(ep, cfg)

        total_reward = 0.0
        steps = 0
        hazards = 0
        reached_goal = False

        while True:
            action = select_epsilon_greedy_action(q_table[state], epsilon, rng)
            next_state, reward, terminated, truncated, info = env.step(action)

            done = terminated or truncated
            # Do not bootstrap on terminal or truncated transitions
            target = (
                reward
                if done
                else reward + cfg.gamma * float(np.max(q_table[next_state]))
            )
            q_table[state][int(action)] += cfg.alpha * (
                target - q_table[state][int(action)]
            )

            total_reward += reward
            steps += 1
            if info.get("entered_hazard", False):
                hazards += 1

            state = next_state
            if done:
                reached_goal = terminated
                break

        episode_rewards.append(total_reward)
        episode_steps.append(steps)
        episode_success.append(reached_goal)
        episode_hazard_entries.append(hazards)
        episode_epsilons.append(epsilon)

    policy = extract_greedy_policy_from_q(env, q_table)
    values = extract_values_from_q(env, q_table)
    training_time = time.perf_counter() - start_time

    return RLResult(
        algorithm="Q-Learning",
        q_table=q_table,
        values=values,
        policy=policy,
        episode_rewards=episode_rewards,
        episode_steps=episode_steps,
        episode_success=episode_success,
        episode_hazard_entries=episode_hazard_entries,
        episode_epsilons=episode_epsilons,
        training_time=training_time,
        config=cfg,
    )


def sarsa(
    env: DeliveryEnv,
    config: Optional[RLConfig] = None,
) -> RLResult:
    """Train a model-free on-policy SARSA agent via environment interaction."""
    cfg = config or RLConfig()
    start_time = time.perf_counter()

    rng = np.random.default_rng(cfg.seed)
    q_table = _init_q_table(env)

    episode_rewards: List[float] = []
    episode_steps: List[int] = []
    episode_success: List[bool] = []
    episode_hazard_entries: List[int] = []
    episode_epsilons: List[float] = []

    for ep in range(cfg.episodes):
        ep_seed = int(rng.integers(0, 2**31 - 1))
        state = env.reset(seed=ep_seed)
        epsilon = compute_epsilon(ep, cfg)
        action = select_epsilon_greedy_action(q_table[state], epsilon, rng)

        total_reward = 0.0
        steps = 0
        hazards = 0
        reached_goal = False

        while True:
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            if done:
                # Do not bootstrap on terminal or truncated transitions
                target = reward
                q_table[state][int(action)] += cfg.alpha * (
                    target - q_table[state][int(action)]
                )
            else:
                next_action = select_epsilon_greedy_action(
                    q_table[next_state], epsilon, rng
                )
                target = reward + cfg.gamma * float(
                    q_table[next_state][int(next_action)]
                )
                q_table[state][int(action)] += cfg.alpha * (
                    target - q_table[state][int(action)]
                )
                action = next_action

            total_reward += reward
            steps += 1
            if info.get("entered_hazard", False):
                hazards += 1

            state = next_state
            if done:
                reached_goal = terminated
                break

        episode_rewards.append(total_reward)
        episode_steps.append(steps)
        episode_success.append(reached_goal)
        episode_hazard_entries.append(hazards)
        episode_epsilons.append(epsilon)

    policy = extract_greedy_policy_from_q(env, q_table)
    values = extract_values_from_q(env, q_table)
    training_time = time.perf_counter() - start_time

    return RLResult(
        algorithm="SARSA",
        q_table=q_table,
        values=values,
        policy=policy,
        episode_rewards=episode_rewards,
        episode_steps=episode_steps,
        episode_success=episode_success,
        episode_hazard_entries=episode_hazard_entries,
        episode_epsilons=episode_epsilons,
        training_time=training_time,
        config=cfg,
    )