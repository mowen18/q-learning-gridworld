"""Custom grid-world environment for tabular Q-learning experiments."""

from __future__ import annotations

from dataclasses import dataclass
import random


Position = tuple[int, int]
State = tuple[Position, Position, Position]
INACTIVE_ENEMY_OFFSET = (999, 999)
VALID_ENEMY_COUNTS = {0, 1, 2}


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
    """Small grid-world environment with one agent, one target, and optional enemies."""

    def __init__(
        self,
        size: int = 7,
        moving_target: bool = False,
        enemy_count: int = 2,
        moving_enemies: bool = True,
        seed: int | None = None,
        normal_reward: float = NORMAL_REWARD,
        enemy_reward: float = ENEMY_REWARD,
        target_reward: float = TARGET_REWARD,
    ):
        if size < 2:
            raise ValueError("size must be at least 2")

        if enemy_count not in VALID_ENEMY_COUNTS:
            raise ValueError("enemy_count must be 0, 1, or 2")

        self.size = size
        self.moving_target = moving_target
        self.enemy_count = enemy_count
        self.moving_enemies = moving_enemies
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

        if self.moving_enemies:
            for enemy in self._active_enemies():
                self._move_entity(enemy, self._random_cardinal_delta())

        if self.moving_target:
            self._move_entity(self.target, self._random_cardinal_delta())

        reward, done = self._reward_done()
        return self.get_state(), reward, done

    def get_state(self) -> State:
        """Return relative positions from the agent to target and enemies."""

        return (
            (self.agent.x - self.target.x, self.agent.y - self.target.y),
            self._enemy_offset(self.enemy1, active=self.enemy_count >= 1),
            self._enemy_offset(self.enemy2, active=self.enemy_count >= 2),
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

    def _active_enemies(self) -> list[GridEntity]:
        if self.enemy_count == 0:
            return []
        if self.enemy_count == 1:
            return [self.enemy1]
        return [self.enemy1, self.enemy2]

    def _enemy_offset(self, enemy: GridEntity, active: bool) -> Position:
        if not active:
            return INACTIVE_ENEMY_OFFSET

        return (self.agent.x - enemy.x, self.agent.y - enemy.y)

    def _clamp(self, value: int) -> int:
        return max(0, min(self.size - 1, value))

    def _reward_done(self) -> tuple[float, bool]:
        if any(
            self._same_position(self.agent, enemy) for enemy in self._active_enemies()
        ):
            return self.enemy_reward, True

        if self._same_position(self.agent, self.target):
            return self.target_reward, True

        return self.normal_reward, False

    @staticmethod
    def _same_position(first: GridEntity, second: GridEntity) -> bool:
        return first.x == second.x and first.y == second.y
