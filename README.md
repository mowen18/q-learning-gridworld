# q-learning-gridworld

This is a from-scratch tabular Q-learning grid-world project. The agent learns from experience in a custom environment where it tries to reach a target while avoiding enemies.

This phase implements the environment, a small tabular Q-learning agent, a minimal training loop, experiment helpers, and reproducible output artifacts: grid entities, movement rules, configurable rewards, configurable enemy difficulty, terminal conditions, q-table access, epsilon-greedy action selection with decay, one-step Q-value updates, per-episode training summaries, curriculum comparisons, CSV summaries, and learning-curve plots.

Later phases will add richer experiment reporting.

## Environment

The environment is a square `size x size` grid with one agent, one target, and up to two active enemies. Entities start at random valid positions when `reset()` is called.

Each `step(action)` follows this order:

1. The agent moves first.
2. Active enemies move next when `moving_enemies=True`.
3. The target moves only when `moving_target=True`.
4. Reward and `done` are evaluated after all movement.

All movement is clamped to the grid bounds.

`enemy_count` controls which enemies are active:

- `0`: no active enemies
- `1`: only enemy 1 is active
- `2`: enemy 1 and enemy 2 are active

When `moving_enemies=False`, active enemies stay stationary. Inactive enemies cannot cause collisions.

## State

The state is represented as relative positions from the agent:

```python
(
    (agent.x - target.x, agent.y - target.y),
    (agent.x - enemy1.x, agent.y - enemy1.y),
    (agent.x - enemy2.x, agent.y - enemy2.y),
)
```

The state shape stays the same for all curriculum variants. Inactive enemy offsets use the sentinel `(999, 999)`, which is impossible in the real grid.

## Actions

Agent actions use 8 directions:

- `0`: up
- `1`: left
- `2`: down
- `3`: right
- `4`: up-right
- `5`: down-left
- `6`: down-right
- `7`: up-left

Enemies and the optional moving target use only the 4 cardinal actions:

- `0`: up
- `1`: left
- `2`: down
- `3`: right

## Rewards And Terminal Conditions

Default rewards:

- Normal move: `-1`, `done=False`
- Agent reaches target: `30`, `done=True`
- Agent collides with either enemy: `-300`, `done=True`

Reward values are configurable when creating `GridWorldEnv`:

```python
env = GridWorldEnv(
    normal_reward=-0.1,
    enemy_reward=-50,
    target_reward=50,
)
```

The environment uses these instance-level reward values internally, and training uses them to classify target-reaching and enemy-collision terminal states.

## Agent

`QLearningAgent` stores a tabular q-table as a dictionary keyed by state. Each state maps to action values, and unseen state/action pairs default to `0.0`.

The agent supports:

- `best_action(state)`: highest-value action with seeded random tie-breaking
- `choose_action(state)`: epsilon-greedy action selection
- `update(state, action, reward, next_state, done)`: one tabular Q-learning update

Epsilon-greedy exploration means the agent usually chooses the best known action, but with probability `epsilon` it explores a random valid action. This helps the q-table discover better paths instead of locking into the first behavior that looks useful.

## Training

`train_agent(env, agent, episodes, max_steps_per_episode)` connects `GridWorldEnv` and `QLearningAgent`.

For each episode it resets the environment, chooses actions with the agent, steps the environment, applies Q-learning updates, and records:

- episode number
- total reward
- steps taken
- whether the target was reached
- whether an enemy was hit
- ending epsilon value

Training can optionally decay exploration after each episode:

```python
agent.epsilon = max(min_epsilon, agent.epsilon * epsilon_decay)
```

The artifact script starts with high exploration and decays toward a floor, so early episodes explore broadly and later episodes exploit learned q-values more often.

`evaluate_agent(env, agent, episodes, max_steps_per_episode)` runs the learned greedy policy separately with `epsilon=0.0`, without updating the q-table, then restores the agent's original epsilon. This helps separate noisy exploratory training curves from learned-policy performance.

## Experiments

`ExperimentConfig` defines one reproducible experiment, including reward values and enemy difficulty. `run_experiment(config)` creates a grid-world environment, creates a Q-learning agent, trains it, and returns summary metrics plus the final q-table size.

`run_default_experiments()` runs two quick comparisons:

- `stationary_target`
- `moving_target`

Experiment summaries include environment size, target movement, enemy count, enemy movement, reward settings, episode count, average reward, average steps, target reach rate, enemy collision rate, final epsilon, and q-table size.

The artifact script now runs a simple curriculum with one fixed reward setup:

1. `target_only`
2. `one_stationary_enemy`
3. `two_stationary_enemies`
4. `two_moving_enemies`
5. `moving_target_and_enemies`

`target_only` is intended as the easiest learnable baseline: the target is stationary and no enemies are active. Stationary enemies add collision risk without stochastic enemy motion. Moving enemies and the moving target are harder stochastic variants, so the current agent should not be read as solving every environment.

## Run Experiments

Run the reproducible demo experiments from the repo root:

```bash
source .venv/bin/activate
python scripts/run_experiments.py
```

The script runs the curriculum with the same fixed reward settings for every variant:

- Normal move: `-1`
- Agent reaches target: `30`
- Agent collides with an active enemy: `-300`

It writes generated artifacts to `outputs/`:

- `experiment_summary.csv`: one row per training experiment with environment settings, reward settings, aggregate reward, step, target-rate, enemy-collision-rate, final-epsilon, and q-table-size metrics
- `evaluation_summary.csv`: one row per greedy-policy evaluation run after training
- `reward_curve.png`: rolling average total reward by episode, starting after the rolling window is full
- `target_rate_curve.png`: rolling target success rate by episode, starting after the rolling window is full
- `enemy_collision_rate_curve.png`: rolling enemy collision rate by episode, starting after the rolling window is full
- `epsilon_curve.png`: epsilon value by episode

This project does not include notebooks yet.
