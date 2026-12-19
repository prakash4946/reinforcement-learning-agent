
"""Train DQN on the gridworld and evaluate against a random baseline.

Evaluation: greedy policy over 200 seeded episodes (same start-state
seeds for both agents), reporting mean return, goal-reach rate and mean
episode length. Writes results.json.
"""
import json
from pathlib import Path
import numpy as np

from src.agent import DQNAgent
from src.env import GridWorld

TRAIN_EPISODES = 1200
EVAL_EPISODES = 200


def evaluate(policy_fn, episodes: int = EVAL_EPISODES, seed0: int = 50_000):
    returns, goals, lengths = [], 0, []
    for ep in range(episodes):
        env = GridWorld()
        state = env.reset(seed=seed0 + ep)
        total, done = 0.0, False
        while not done:
            state, reward, done = env.step(policy_fn(state))
            total += reward
        returns.append(total)
        goals += int(reward == 1.0)
        lengths.append(env.steps)
    return {"mean_return": round(float(np.mean(returns)), 4),
            "goal_rate": round(goals / episodes, 4),
            "mean_episode_length": round(float(np.mean(lengths)), 2)}


def main() -> None:
    env = GridWorld(seed=1)
    agent = DQNAgent()
    episode_returns = []
    for ep in range(TRAIN_EPISODES):
        state = env.reset()
        epsilon = DQNAgent.epsilon_at(ep)
        total, done = 0.0, False
        while not done:
            action = agent.act(state, epsilon)
            next_state, reward, done = env.step(action)
            agent.observe(state, action, reward, next_state, done)
            state, total = next_state, total + reward
        episode_returns.append(total)
    first100 = float(np.mean(episode_returns[:100]))
    last100 = float(np.mean(episode_returns[-100:]))
    print(f"train return: first100 {first100:.3f} -> last100 {last100:.3f}")

    dqn_eval = evaluate(lambda s: agent.act(s, epsilon=0.0))
    rng = np.random.default_rng(77)
    random_eval = evaluate(lambda s: int(rng.integers(4)))
    print("DQN greedy:", dqn_eval)
    print("Random:    ", random_eval)

    results = {
        "environment": "custom 5x5 gridworld, random starts, goal +1, "
                       "traps -1, step penalty -0.02, max 50 steps",
        "train_episodes": TRAIN_EPISODES,
        "train_return_first_100_mean": round(first100, 4),
        "train_return_last_100_mean": round(last100, 4),
        "gradient_steps": agent.grad_steps,
        "eval_episodes": EVAL_EPISODES,
        "dqn_greedy_evaluation": dqn_eval,
        "random_baseline_evaluation": random_eval,
    }
    Path("results.json").write_text(json.dumps(results, indent=2))
    print("Wrote results.json")


if __name__ == "__main__":
    main()
