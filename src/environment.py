"""Gridworld delivery environment for Search, MDP, and RL experiments.

This module is the single source of truth for map layout, actions,
deterministic and stochastic transition dynamics, movement costs, rewards,
and terminal/truncation rules.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Dict, List, Optional, Tuple

import numpy as np

State = Tuple[int, int]


class Action(IntEnum):
    """Discrete four-directional movement actions."""

    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3


ACTION_DELTAS: Dict[Action, Tuple[int, int]] = {
    Action.UP: (-1, 0),
    Action.DOWN: (1, 0),
    Action.LEFT: (0, -1),
    Action.RIGHT: (0, 1),
}

PERPENDICULAR_ACTIONS: Dict[Action, Tuple[Action, Action]] = {
    Action.UP: (Action.LEFT, Action.RIGHT),
    Action.DOWN: (Action.LEFT, Action.RIGHT),
    Action.LEFT: (Action.UP, Action.DOWN),
    Action.RIGHT: (Action.UP, Action.DOWN),
}

ACTION_ARROWS: Dict[Action, str] = {
    Action.UP: "↑",
    Action.DOWN: "↓",
    Action.LEFT: "←",
    Action.RIGHT: "→",
}


class CellType:
    """Grid cell symbols."""

    NORMAL = "."
    TRAFFIC = "T"
    HAZARD = "!"
    OBSTACLE = "#"
    START = "S"
    GOAL = "G"


# Default 5x5 city delivery map with a short risky route near hazards
# and a longer safer alternative.
DEFAULT_GRID_5X5: Tuple[str, ...] = (
    "S..T.",
    "##.!.",
    ".....",
    ".!##.",
    "....G",
)


@dataclass(frozen=True)
class EnvConfig:
    """Configuration parameters for the delivery environment."""

    grid_layout: Tuple[str, ...] = DEFAULT_GRID_5X5
    p_slip: float = 0.0
    max_steps: int = 200
    seed: int = 42

    # Positive movement costs used by Classical Search
    cost_normal: float = 1.0
    cost_traffic: float = 5.0
    cost_hazard: float = 20.0
    cost_goal: float = 1.0  # Keeps Manhattan distance * 1 strictly admissible

    # Rewards used by MDP and Reinforcement Learning
    reward_normal: float = -1.0
    reward_traffic: float = -5.0
    reward_hazard: float = -20.0
    reward_goal: float = 100.0
    reward_stay: float = -1.0


class DeliveryEnv:
    """Gridworld delivery environment supporting deterministic & stochastic modes."""

    def __init__(self, config: Optional[EnvConfig] = None) -> None:
        self.config: EnvConfig = config or EnvConfig()
        if not (0.0 <= self.config.p_slip <= 1.0):
            raise ValueError(f"p_slip must be in [0, 1], got {self.config.p_slip}.")

        self.grid: List[List[str]] = [list(row) for row in self.config.grid_layout]
        self.rows: int = len(self.grid)
        self.cols: int = len(self.grid[0]) if self.rows > 0 else 0

        if self.rows == 0 or any(len(row) != self.cols for row in self.grid):
            raise ValueError("Grid layout must be a non-empty rectangular grid.")

        self.start: State = self._find_unique_cell(CellType.START)
        self.goal: State = self._find_unique_cell(CellType.GOAL)
        self.actions: Tuple[Action, ...] = tuple(Action)

        self._rng: np.random.Generator = np.random.default_rng(self.config.seed)
        self.current_state: State = self.start
        self.step_count: int = 0

    def _find_unique_cell(self, symbol: str) -> State:
        """Locate a unique special cell (Start or Goal) on the grid."""
        matches = [
            (r, c)
            for r in range(self.rows)
            for c in range(self.cols)
            if self.grid[r][c] == symbol
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Expected exactly one '{symbol}' cell, found {len(matches)}."
            )
        return matches[0]

    def cell_type(self, state: State) -> str:
        """Return the cell symbol at the given (row, col) state."""
        r, c = state
        return self.grid[r][c]

    def in_bounds(self, state: State) -> bool:
        """Check whether (row, col) lies within grid boundaries."""
        r, c = state
        return 0 <= r < self.rows and 0 <= c < self.cols

    def is_obstacle(self, state: State) -> bool:
        """Return True if the cell is an impassable obstacle."""
        return self.cell_type(state) == CellType.OBSTACLE

    def is_traversable(self, state: State) -> bool:
        """Return True if the state is inside the grid and not an obstacle."""
        return self.in_bounds(state) and not self.is_obstacle(state)

    def is_terminal(self, state: State) -> bool:
        """Return True if the state is the terminal Goal cell."""
        return state == self.goal

    def get_traversable_states(self) -> List[State]:
        """Return all valid non-obstacle states in row-major order."""
        return [
            (r, c)
            for r in range(self.rows)
            for c in range(self.cols)
            if not self.is_obstacle((r, c))
        ]

    def _attempt_move(self, state: State, action: Action) -> State:
        """Apply a single directional move, staying in place on collision."""
        dr, dc = ACTION_DELTAS[action]
        candidate = (state[0] + dr, state[1] + dc)
        if self.is_traversable(candidate):
            return candidate
        return state

    def get_step_cost(self, state: State, next_state: State) -> float:
        """Return positive search cost for transitioning from state to next_state.

        Costs are charged based on the destination cell. Staying in place due to
        a collision incurs the normal movement cost (not repeated hazard cost).
        """
        if next_state == state:
            return self.config.cost_normal

        cell = self.cell_type(next_state)
        if cell == CellType.TRAFFIC:
            return self.config.cost_traffic
        if cell == CellType.HAZARD:
            return self.config.cost_hazard
        if cell == CellType.GOAL:
            return self.config.cost_goal
        return self.config.cost_normal

    def get_reward(self, state: State, next_state: State) -> float:
        """Return MDP/RL reward for transitioning from state to next_state.

        Hazard penalty (-20) is applied only upon entering a Hazard cell from a
        different cell; staying in place after a collision incurs reward_stay (-1).
        """
        if self.is_terminal(state):
            return 0.0

        if next_state == state:
            return self.config.reward_stay

        cell = self.cell_type(next_state)
        if cell == CellType.GOAL:
            return self.config.reward_goal
        if cell == CellType.HAZARD:
            return self.config.reward_hazard
        if cell == CellType.TRAFFIC:
            return self.config.reward_traffic
        return self.config.reward_normal

    def get_transition_distribution(
        self, state: State, action: Action
    ) -> Dict[State, float]:
        """Return P(s' | s, a) with probabilities aggregated over duplicate outcomes."""
        if not self.is_traversable(state):
            raise ValueError(f"State {state} is not traversable.")

        if self.is_terminal(state):
            return {state: 1.0}

        p_slip = self.config.p_slip
        p_intended = 1.0 - p_slip
        p_side = p_slip / 2.0

        left_slip, right_slip = PERPENDICULAR_ACTIONS[action]
        outcomes = [
            (self._attempt_move(state, action), p_intended),
            (self._attempt_move(state, left_slip), p_side),
            (self._attempt_move(state, right_slip), p_side),
        ]

        distribution: Dict[State, float] = {}
        for next_state, prob in outcomes:
            if prob > 0.0:
                distribution[next_state] = distribution.get(next_state, 0.0) + prob

        return distribution

    def get_neighbors(self, state: State) -> List[Tuple[Action, State, float]]:
        """Return deterministic neighbors (action, next_state, cost) for Search."""
        if self.is_terminal(state):
            return []

        neighbors: List[Tuple[Action, State, float]] = []
        for action in self.actions:
            next_state = self._attempt_move(state, action)
            if next_state != state:
                cost = self.get_step_cost(state, next_state)
                neighbors.append((action, next_state, cost))
        return neighbors

    def sample_transition(
        self,
        state: State,
        action: Action,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[State, float, bool]:
        """Sample (next_state, reward, terminated) from P(s' | s, a)."""
        generator = rng if rng is not None else self._rng
        dist = self.get_transition_distribution(state, action)
        next_states = list(dist.keys())
        probs = np.array(list(dist.values()), dtype=np.float64)

        idx = int(generator.choice(len(next_states), p=probs))
        next_state = next_states[idx]
        reward = self.get_reward(state, next_state)
        terminated = self.is_terminal(next_state)
        return next_state, reward, terminated

    def reset(self, seed: Optional[int] = None) -> State:
        """Reset the environment to the Start state."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.current_state = self.start
        self.step_count = 0
        return self.current_state

    def step(
        self, action: Action
    ) -> Tuple[State, float, bool, bool, Dict[str, object]]:
        """Execute one step in the environment.

        Returns:
            (next_state, reward, terminated, truncated, info)
        """
        if self.is_terminal(self.current_state):
            return (
                self.current_state,
                0.0,
                True,
                False,
                {"entered_hazard": False, "step_cost": 0.0},
            )

        prev_state = self.current_state
        next_state, reward, terminated = self.sample_transition(
            prev_state, action, self._rng
        )
        self.current_state = next_state
        self.step_count += 1

        truncated = (not terminated) and (self.step_count >= self.config.max_steps)
        entered_hazard = (
            next_state != prev_state and self.cell_type(next_state) == CellType.HAZARD
        )
        step_cost = self.get_step_cost(prev_state, next_state)

        info: Dict[str, object] = {
            "entered_hazard": entered_hazard,
            "step_cost": step_cost,
        }
        return next_state, reward, terminated, truncated, info