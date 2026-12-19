# reinforcement-learning-agent

A **Deep Q-Network (DQN)** implemented from scratch in numpy — MLP
Q-network with manual backprop, experience replay, target network and
epsilon-greedy exploration — learning to navigate a custom gridworld.
No gym, no deep-learning framework.

## Environment

5×5 grid (`src/env.py`): random start cell each episode, goal at (4, 4)
worth +1, two trap cells worth −1 (terminal), two impassable obstacles,
−0.02 per step, 50-step limit. Random starts force a policy for the whole
grid rather than one memorised path. State is a 25-dim one-hot.

## Approach

- `src/agent.py`
  - `QNetwork`: 25→64→64→4 MLP, manual backprop, Adam, Huber TD loss.
  - `ReplayBuffer`: uniform experience replay (capacity 20k).
  - `DQNAgent`: epsilon-greedy (ε decays 1.0→0.05 over 600 episodes),
    target network hard-synced every 200 gradient steps, γ=0.95.
- `demo.py` — trains for 1200 episodes, then evaluates the greedy
  policy vs a random baseline over 200 seeded episodes (identical
  start-state seeds for both).

## How to run

```bash
pip install -r requirements.txt
python3 demo.py                       # writes results.json
python3 -m unittest discover -s tests -v
```

## Actual results (from `python3 demo.py`, see `results.json`)

Training return improved from -0.4294 (first 100 episodes, mostly
exploration) to 0.908 (last 100). Greedy evaluation over
200 seeded episodes:

| Policy | Mean return | Goal rate | Mean episode length |
|---|---|---|---|
| DQN (greedy) | 0.936 | 1.0 | 4.2 |
| Random | -0.7963 | 0.19 | 10.3 |

## Limitations

- One-hot tabular-style state on a tiny deterministic grid: a tabular
  Q-learner would also solve this. The point is the DQN machinery
  (replay, target network, function approximation), which is what scales
  to pixel/state-vector inputs — but that scaling is not demonstrated here.
- No Double DQN / duelling / prioritised replay; vanilla DQN can
  overestimate Q-values, visible as occasional suboptimal detours.
- Single training seed; RL results are seed-sensitive and a serious study
  would average over many runs.
- Deterministic transitions and dense-ish reward (step penalty) make
  exploration easy compared with sparse-reward environments.
