"""Tabular Q-learning agent."""

from __future__ import annotations

import random
from typing import Hashable, Iterable


class QLearningAgent:
    """Small tabular Q-learning agent with epsilon-greedy action selection."""

    def __init__(
        self,
        actions: Iterable[int],
        learning_rate: float = 0.1,
        discount_factor: float = 0.95,
        epsilon: float = 0.1,
        seed: int | None = None,
    ) -> None:
        self.actions = list(actions)
        if not self.actions:
            raise ValueError("actions must not be empty")

        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.rng = random.Random(seed)
        self.q_table: dict[Hashable, dict[int, float]] = {}

    def get_q_value(self, state: Hashable, action: int) -> float:
        """Return Q(state, action), defaulting unseen pairs to 0.0."""

        self._validate_action(action)
        return self.q_table.get(state, {}).get(action, 0.0)

    def set_q_value(self, state: Hashable, action: int, value: float) -> None:
        """Set Q(state, action)."""

        self._validate_action(action)
        self.q_table.setdefault(state, {})[action] = float(value)

    def best_action(self, state: Hashable) -> int:
        """Return a highest-value action, breaking ties with the agent RNG."""

        q_values = {action: self.get_q_value(state, action) for action in self.actions}
        best_value = max(q_values.values())
        tied_actions = [
            action for action, value in q_values.items() if value == best_value
        ]
        return self.rng.choice(tied_actions)

    def choose_action(self, state: Hashable) -> int:
        """Choose an action with epsilon-greedy exploration."""

        if self.rng.random() < self.epsilon:
            return self.rng.choice(self.actions)

        return self.best_action(state)

    def update(
        self,
        state: Hashable,
        action: int,
        reward: float,
        next_state: Hashable,
        done: bool,
    ) -> float:
        """Apply one tabular Q-learning update and return the new Q-value."""

        self._validate_action(action)
        old_q = self.get_q_value(state, action)

        if done:
            target = reward
        else:
            next_best_q = max(
                self.get_q_value(next_state, next_action)
                for next_action in self.actions
            )
            target = reward + self.discount_factor * next_best_q

        new_q = old_q + self.learning_rate * (target - old_q)
        self.set_q_value(state, action, new_q)
        return new_q

    def _validate_action(self, action: int) -> None:
        if action not in self.actions:
            raise ValueError(f"invalid action: {action}")
