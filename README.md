# q-learning-gridworld

A small educational reinforcement learning project with from-scratch tabular Q-learning in a custom grid-world.

The agent learns to reach a target on a square grid. The easiest curriculum variant has only a stationary target. Harder variants add stationary enemies, moving enemies, and a moving target. The goal is not to claim a solved benchmark; it is to show a clear, inspectable Q-learning implementation and a simple experiment loop that finds a learnable baseline.

## What This Project Demonstrates

- A custom grid-world environment with deterministic and stochastic variants
- A from-scratch tabular Q-learning agent
- Epsilon-greedy exploration with per-episode decay
- Training summaries for reward, steps, target reach rate, and enemy collision rate
- Greedy evaluation after training with `epsilon=0.0`
- Reproducible curriculum experiments and README-ready artifacts

## Environment

The environment is a square `size x size` grid with one agent, one target, and up to two active enemies. Entities start at random valid positions when `reset()` is called.

Each `step(action)` follows this order:

1. The agent moves first.
2. Active enemies move next when `moving_enemies=True`.
3. The target moves only when `moving_target=True`.
4. Reward and `done` are evaluated after all movement.

All movement is clamped to the grid bounds.

Enemy difficulty is configurable:

- `enemy_count=0`: no active enemies
- `enemy_count=1`: only enemy 1 is active
- `enemy_count=2`: enemy 1 and enemy 2 are active
- `moving_enemies=False`: active enemies stay stationary
- `moving_enemies=True`: active enemies move randomly using cardinal actions

Inactive enemies cannot cause collisions.

## State Representation

The state is represented as relative offsets from the agent:

```python
(
    (agent.x - target.x, agent.y - target.y),
    (agent.x - enemy1.x, agent.y - enemy1.y),
    (agent.x - enemy2.x, agent.y - enemy2.y),
)
```

The state shape stays stable across all curriculum variants. Inactive enemy offsets use the sentinel `(999, 999)`, which is impossible in the real grid.

## Actions

The agent can move in 8 directions:

- `0`: up
- `1`: left
- `2`: down
- `3`: right
- `4`: up-right
- `5`: down-left
- `6`: down-right
- `7`: up-left

Enemies and the optional moving target use only the 4 cardinal actions.

## Rewards

The curriculum experiments use one fixed reward setup:

- Normal move: `-1`
- Agent reaches target: `30`, terminal
- Agent collides with an active enemy: `-300`, terminal

Reward values are configurable in `GridWorldEnv`, but the included portfolio artifacts intentionally avoid reward-scheme comparisons so the curriculum difficulty is easier to read.

## Q-Learning Agent

`QLearningAgent` stores a tabular q-table as a dictionary keyed by state. Each state maps to action values, and unseen state/action pairs default to `0.0`.

The agent supports:

- `best_action(state)`: highest-value action with seeded random tie-breaking
- `choose_action(state)`: epsilon-greedy action selection
- `update(state, action, reward, next_state, done)`: one Q-learning update

## Training And Epsilon Decay

`train_agent()` runs episodes, updates the q-table, and records per-episode metrics:

- total reward
- steps taken
- whether the target was reached
- whether an enemy was hit
- ending epsilon value

The experiment script starts with `epsilon=1.0` and decays exploration toward `min_epsilon=0.05`. After training, `evaluate_agent()` temporarily sets `epsilon=0.0`, runs the learned greedy policy without updating the q-table, and restores the original epsilon.

## Curriculum Experiments

`scripts/run_experiments.py` runs five variants with the same reward setup:

1. `target_only`: stationary target, no enemies
2. `one_stationary_enemy`: stationary target, one stationary enemy
3. `two_stationary_enemies`: stationary target, two stationary enemies
4. `two_moving_enemies`: stationary target, two moving enemies
5. `moving_target_and_enemies`: moving target, two moving enemies

`target_only` is the easiest learnable baseline. The enemy and moving-target variants are intentionally harder and more stochastic, so their curves remain noisier.

## Results

The `target_only` baseline shows clear learning in the current reproducible run. Its rolling reward improved from about `-9.98` in the first full rolling window to about `27.36` in the final rolling window. Its rolling target reach rate reached `1.00`, and greedy evaluation reached the target in `100%` of episodes.

![Target-only reward curve](images/target_only_reward_curve.png)

![Target-only target-rate curve](images/target_only_target_rate_curve.png)

The combined curriculum plots show how the harder variants behave under the same simple training setup:

![Curriculum reward curve](images/reward_curve.png)

![Curriculum target-rate curve](images/target_rate_curve.png)

Greedy evaluation summary from the current artifact run:

| Experiment | Target Rate | Enemy Collision Rate | Average Steps | Average Reward |
| --- | ---: | ---: | ---: | ---: |
| `target_only` | 1.00 | 0.00 | 3.51 | 27.49 |
| `one_stationary_enemy` | 0.85 | 0.03 | 21.56 | -4.18 |
| `two_stationary_enemies` | 0.37 | 0.61 | 24.37 | -195.29 |
| `two_moving_enemies` | 0.27 | 0.68 | 23.03 | -217.98 |
| `moving_target_and_enemies` | 0.31 | 0.67 | 27.15 | -217.87 |

The tracked CSV version is available at [images/evaluation_summary.csv](images/evaluation_summary.csv).

## How To Run

From the repo root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest
python scripts/run_experiments.py
```

The experiment script writes generated artifacts to `outputs/`. That directory is ignored by git. The repository tracks selected example artifacts in `images/` for GitHub display.

## Project Structure

```text
src/q_learning_gridworld/
  environment.py
  agent.py
  training.py
  experiments.py
  plotting.py
scripts/run_experiments.py
tests/
images/
outputs/
```

## Limitations

- This is a small educational reinforcement learning project, not an advanced RL system.
- The agent uses tabular Q-learning, so it is intended for small discrete state spaces.
- Harder stochastic variants remain noisy with this simple setup.
- The project does not include neural networks, OpenCV visualization, notebooks, or production deployment code.
