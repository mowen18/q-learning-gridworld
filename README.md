# q-learning-gridworld

This is a from-scratch tabular Q-learning grid-world project. The agent learns from experience in a custom environment where it tries to reach a target while avoiding enemies.

This phase implements the environment, a small tabular Q-learning agent, a minimal training loop, experiment helpers, and reproducible output artifacts: grid entities, movement rules, configurable rewards, terminal conditions, q-table access, epsilon-greedy action selection with decay, one-step Q-value updates, per-episode training summaries, reward-sensitivity comparisons, CSV summaries, and learning-curve plots.

Later phases will add richer experiment reporting.

## Environment

The environment is a square `size x size` grid with one agent, one target, and two enemies. Entities start at random valid positions when `reset()` is called.

Each `step(action)` follows this order:

1. The agent moves first.
2. Enemy 1 and enemy 2 move next.
3. The target moves only when `moving_target=True`.
4. Reward and `done` are evaluated after all movement.

All movement is clamped to the grid bounds.

## State

The state is represented as relative positions from the agent:

```python
(
    (agent.x - target.x, agent.y - target.y),
    (agent.x - enemy1.x, agent.y - enemy1.y),
    (agent.x - enemy2.x, agent.y - enemy2.y),
)
```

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

## Experiments

`ExperimentConfig` defines one reproducible experiment, including reward values. `run_experiment(config)` creates a grid-world environment, creates a Q-learning agent, trains it, and returns summary metrics plus the final q-table size.

`run_default_experiments()` runs two quick comparisons:

- `stationary_target`
- `moving_target`

Experiment summaries include episode count, average reward, average steps, target reach rate, and enemy collision rate.

The stationary-target setup is the main learning baseline because the goal does not move while the agent learns. The moving-target setup remains available as a harder stochastic variant because the target can move after the enemies on each step.

The artifact script currently focuses on reward sensitivity in the stationary-target baseline. The goal is to see how reward design affects the learning curves before changing the environment structure. The stochastic enemy movement keeps the environment difficult, so the current agent should not be read as fully solving the grid-world.

## Run Experiments

Run the reproducible demo experiments from the repo root:

```bash
source .venv/bin/activate
python scripts/run_experiments.py
```

The script runs several reward schemes with the same environment structure and writes generated artifacts to `outputs/`:

- `experiment_summary.csv`: one row per experiment with reward settings, aggregate reward, step, target-rate, enemy-collision-rate, final-epsilon, and q-table-size metrics
- `reward_curve.png`: rolling average total reward by episode, starting after the rolling window is full
- `target_rate_curve.png`: rolling target success rate by episode, starting after the rolling window is full
- `enemy_collision_rate_curve.png`: rolling enemy collision rate by episode, starting after the rolling window is full
- `epsilon_curve.png`: epsilon value by episode

The default artifact run compares baseline rewards, less harsh enemy penalties, more balanced target/enemy rewards, target-heavy rewards, and a low step-cost variant with reproducible seeds.

This project does not include notebooks yet.
