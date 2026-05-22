"""Custom grid-world environment for tabular Q-learning experiments."""

from __future__ import annotations

from dataclasses import dataclass
import random


Position = tuple[int, int]
State = tuple[Position, Position, Position]


@dataclass
class GridEntity:
    """Entity location on the grid."""

    x: int
    y: int


AGENT_ACTIONS = {
    0: (0, -1),  # up
    1: (-1, 0),  # left
    2: (0, 1),  # down
    3: (1, 0),  # right
    4: (1, -1),  # up-right
    5: (-1, 1),  # down-left
    6: (1, 1),  # down-right
    7: (-1, -1),  # up-left
}

CARDINAL_ACTIONS = {
    0: (0, -1),  # up
    1: (-1, 0),  # left
    2: (0, 1),  # down
    3: (1, 0),  # right
}

NORMAL_REWARD = -1
ENEMY_REWARD = -300
TARGET_REWARD = 30


class GridWorldEnv:
    """Small grid-world environment with one agent, one target, and two enemies."""

    def __init__(
        self,
        size: int = 7,
        moving_target: bool = False,
        seed: int | None = None,
        normal_reward: float = NORMAL_REWARD,
        enemy_reward: float = ENEMY_REWARD,
        target_reward: float = TARGET_REWARD,
    ):
        if size < 2:
            raise ValueError("size must be at least 2")

        self.size = size
        self.moving_target = moving_target
        self.normal_reward = normal_reward
        self.enemy_reward = enemy_reward
        self.target_reward = target_reward
        self.rng = random.Random(seed)

        self.agent = GridEntity(0, 0)
        self.target = GridEntity(0, 0)
        self.enemy1 = GridEntity(0, 0)
        self.enemy2 = GridEntity(0, 0)

    def reset(self) -> State:
        """Place entities at random valid positions and return the initial state."""

        positions = self._starting_positions(4)
        self.agent = GridEntity(*positions[0])
        self.target = GridEntity(*positions[1])
        self.enemy1 = GridEntity(*positions[2])
        self.enemy2 = GridEntity(*positions[3])
        return self.get_state()

    def step(self, action: int) -> tuple[State, float, bool]:
        """Advance the environment one step."""

        if action not in AGENT_ACTIONS:
            raise ValueError(f"invalid action: {action}")

        self._move_entity(self.agent, AGENT_ACTIONS[action])
        self._move_entity(self.enemy1, self._random_cardinal_delta())
        self._move_entity(self.enemy2, self._random_cardinal_delta())

        if self.moving_target:
            self._move_entity(self.target, self._random_cardinal_delta())

        reward, done = self._reward_done()
        return self.get_state(), reward, done

    def get_state(self) -> State:
        """Return relative positions from the agent to target and enemies."""

        return (
            (self.agent.x - self.target.x, self.agent.y - self.target.y),
            (self.agent.x - self.enemy1.x, self.agent.y - self.enemy1.y),
            (self.agent.x - self.enemy2.x, self.agent.y - self.enemy2.y),
        )

    def _starting_positions(self, count: int) -> list[Position]:
        all_positions = [(x, y) for x in range(self.size) for y in range(self.size)]

        if len(all_positions) >= count:
            return self.rng.sample(all_positions, count)

        return [self.rng.choice(all_positions) for _ in range(count)]

    def _random_cardinal_delta(self) -> Position:
        action = self.rng.choice(tuple(CARDINAL_ACTIONS))
        return CARDINAL_ACTIONS[action]

    def _move_entity(self, entity: GridEntity, delta: Position) -> None:
        dx, dy = delta
        entity.x = self._clamp(entity.x + dx)
        entity.y = self._clamp(entity.y + dy)

    def _clamp(self, value: int) -> int:
        return max(0, min(self.size - 1, value))

    def _reward_done(self) -> tuple[float, bool]:
        if self._same_position(self.agent, self.enemy1) or self._same_position(
            self.agent, self.enemy2
        ):
            return self.enemy_reward, True

        if self._same_position(self.agent, self.target):
            return self.target_reward, True

        return self.normal_reward, False

    @staticmethod
    def _same_position(first: GridEntity, second: GridEntity) -> bool:
        return first.x == second.x and first.y == second.y
