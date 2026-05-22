# q-learning-gridworld

This is a from-scratch tabular Q-learning grid-world project. The agent will learn to reach a target while avoiding enemies in a custom environment.

This phase implements the environment, a small tabular Q-learning agent, a minimal training loop, experiment helpers, and reproducible output artifacts: grid entities, movement rules, rewards, terminal conditions, q-table access, epsilon-greedy action selection, one-step Q-value updates, per-episode training summaries, stationary-vs-moving target comparisons, CSV summaries, and learning-curve plots.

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

- Normal move: `-1`, `done=False`
- Agent reaches target: `30`, `done=True`
- Agent collides with either enemy: `-300`, `done=True`

## Agent

`QLearningAgent` stores a tabular q-table as a dictionary keyed by state. Each state maps to action values, and unseen state/action pairs default to `0.0`.

The agent supports:

- `best_action(state)`: highest-value action with seeded random tie-breaking
- `choose_action(state)`: epsilon-greedy action selection
- `update(state, action, reward, next_state, done)`: one tabular Q-learning update

## Training

`train_agent(env, agent, episodes, max_steps_per_episode)` connects `GridWorldEnv` and `QLearningAgent`.

For each episode it resets the environment, chooses actions with the agent, steps the environment, applies Q-learning updates, and records:

- episode number
- total reward
- steps taken
- whether the target was reached
- whether an enemy was hit

This project does not include experiment comparison scripts or plots yet.

## Experiments

`ExperimentConfig` defines one reproducible experiment. `run_experiment(config)` creates a grid-world environment, creates a Q-learning agent, trains it, and returns summary metrics plus the final q-table size.

`run_default_experiments()` runs two quick comparisons:

- `stationary_target`
- `moving_target`

Experiment summaries include episode count, average reward, average steps, target reach rate, and enemy collision rate.

## Run Experiments

Run the reproducible demo experiments from the repo root:

```bash
source .venv/bin/activate
python scripts/run_experiments.py
```

The script writes generated artifacts to `outputs/`:

- `experiment_summary.csv`: one row per experiment with aggregate reward, step, target-rate, enemy-collision-rate, and q-table-size metrics
- `reward_curve.png`: rolling average total reward by episode
- `target_rate_curve.png`: rolling target success rate by episode
- `enemy_collision_rate_curve.png`: rolling enemy collision rate by episode

The default artifact run compares `stationary_target` and `moving_target` with reproducible seeds.

This project does not include notebooks yet.
