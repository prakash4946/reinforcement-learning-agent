
"""Deep Q-Network from scratch in numpy.

Components, all hand-implemented:
  * MLP Q-network (25 -> 64 -> 64 -> 4) with manual backprop and Adam;
  * experience replay buffer (uniform sampling);
  * target network, hard-synced every N gradient steps;
  * epsilon-greedy exploration with exponential decay;
  * Huber loss on the TD error (as in the original DQN paper).
"""
from __future__ import annotations
import copy
from collections import deque
import numpy as np


MAX_DIM = 4_096
MAX_CAPACITY = 1_000_000


def _check_dim(value, name, maximum=MAX_DIM):
    if (not isinstance(value, int) or isinstance(value, bool)
            or not 1 <= value <= maximum):
        raise ValueError(f"{name} must be an integer in [1, {maximum}]")


class QNetwork:
    def __init__(self, state_dim: int = 25, hidden: int = 64,
                 n_actions: int = 4, seed: int = 2):
        _check_dim(state_dim, "state_dim")
        _check_dim(hidden, "hidden")
        _check_dim(n_actions, "n_actions")
        self.state_dim, self.n_actions = state_dim, n_actions
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2 / state_dim), (state_dim, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, np.sqrt(2 / hidden), (hidden, hidden))
        self.b2 = np.zeros(hidden)
        self.W3 = rng.normal(0, np.sqrt(2 / hidden), (hidden, n_actions))
        self.b3 = np.zeros(n_actions)
        self._adam_state()

    def params(self):
        return [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]

    def _adam_state(self):
        self.m = [np.zeros_like(p) for p in self.params()]
        self.v = [np.zeros_like(p) for p in self.params()]
        self.t = 0

    def forward(self, states: np.ndarray):
        h1_pre = states @ self.W1 + self.b1
        h1 = np.maximum(h1_pre, 0)
        h2_pre = h1 @ self.W2 + self.b2
        h2 = np.maximum(h2_pre, 0)
        q = h2 @ self.W3 + self.b3
        return q, (states, h1_pre, h1, h2_pre, h2)

    def predict(self, states: np.ndarray) -> np.ndarray:
        try:
            states = np.atleast_2d(np.asarray(states, dtype=float))
        except (TypeError, ValueError) as exc:
            raise ValueError("states must be numeric") from exc
        if states.ndim != 2 or states.shape[1] != self.state_dim \
                or states.shape[0] == 0 or not np.all(np.isfinite(states)):
            raise ValueError(f"states must be finite with shape "
                             f"(N, {self.state_dim})")
        return self.forward(states)[0]

    def train_batch(self, states, actions, targets, lr: float = 1e-3) -> float:
        """One Adam step on Huber TD loss for the taken actions."""
        states = np.atleast_2d(np.asarray(states, dtype=float))
        actions = np.asarray(actions)
        targets = np.asarray(targets, dtype=float)
        if states.ndim != 2 or states.shape[1] != self.state_dim \
                or len(states) == 0 or len(actions) != len(states) \
                or len(targets) != len(states) \
                or not np.all(np.isfinite(states)) \
                or not np.all(np.isfinite(targets)) \
                or actions.min() < 0 or actions.max() >= self.n_actions \
                or not np.all(actions == actions.astype(int)):
            raise ValueError("states/actions/targets must be aligned, "
                             "finite, with valid action ids")
        if not np.isfinite(lr) or lr <= 0:
            raise ValueError("lr must be finite and positive")
        actions = actions.astype(int)
        q, (x, h1_pre, h1, h2_pre, h2) = self.forward(states)
        n = len(states)
        q_taken = q[np.arange(n), actions]
        td = q_taken - targets
        huber = np.where(np.abs(td) <= 1, 0.5 * td ** 2, np.abs(td) - 0.5)
        dq = np.zeros_like(q)
        dq[np.arange(n), actions] = np.clip(td, -1, 1) / n
        dW3, db3 = h2.T @ dq, dq.sum(0)
        dh2 = (dq @ self.W3.T) * (h2_pre > 0)
        dW2, db2 = h1.T @ dh2, dh2.sum(0)
        dh1 = (dh2 @ self.W2.T) * (h1_pre > 0)
        dW1, db1 = x.T @ dh1, dh1.sum(0)
        grads = [dW1, db1, dW2, db2, dW3, db3]
        self.t += 1
        params = self.params()
        for i in range(len(params)):
            self.m[i] = 0.9 * self.m[i] + 0.1 * grads[i]
            self.v[i] = 0.999 * self.v[i] + 0.001 * grads[i] ** 2
            m_hat = self.m[i] / (1 - 0.9 ** self.t)
            v_hat = self.v[i] / (1 - 0.999 ** self.t)
            params[i] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        self.W1, self.b1, self.W2, self.b2, self.W3, self.b3 = params
        return float(np.mean(huber))

    def clone(self) -> "QNetwork":
        return copy.deepcopy(self)


class ReplayBuffer:
    def __init__(self, capacity: int = 20_000):
        _check_dim(capacity, "capacity", MAX_CAPACITY)
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done) -> None:
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch: int, rng: np.random.Generator):
        _check_dim(batch, "batch", MAX_CAPACITY)
        if len(self.buffer) == 0:
            raise ValueError("cannot sample from an empty replay buffer")
        idx = rng.integers(0, len(self.buffer), size=batch)
        rows = [self.buffer[i] for i in idx]
        states = np.array([r[0] for r in rows])
        actions = np.array([r[1] for r in rows])
        rewards = np.array([r[2] for r in rows], dtype=float)
        next_states = np.array([r[3] for r in rows])
        dones = np.array([r[4] for r in rows], dtype=float)
        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    def __init__(self, gamma: float = 0.95, lr: float = 1e-3,
                 batch: int = 64, target_sync: int = 200, seed: int = 2):
        if not np.isfinite(gamma) or not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1]")
        if not np.isfinite(lr) or lr <= 0:
            raise ValueError("lr must be finite and positive")
        _check_dim(batch, "batch", MAX_CAPACITY)
        _check_dim(target_sync, "target_sync", MAX_CAPACITY)
        self.online = QNetwork(seed=seed)
        self.target = self.online.clone()
        self.buffer = ReplayBuffer()
        self.gamma, self.lr, self.batch = gamma, lr, batch
        self.target_sync = target_sync
        self.grad_steps = 0
        self.rng = np.random.default_rng(seed + 100)

    def act(self, state, epsilon: float) -> int:
        if not np.isfinite(epsilon) or not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must be in [0, 1]")
        if self.rng.random() < epsilon:
            return int(self.rng.integers(4))
        return int(np.argmax(self.online.predict(state)[0]))

    def observe(self, state, action, reward, next_state, done) -> float | None:
        self.buffer.push(state, action, reward, next_state, done)
        if len(self.buffer) < self.batch:
            return None
        states, actions, rewards, next_states, dones = \
            self.buffer.sample(self.batch, self.rng)
        next_q = self.target.predict(next_states).max(axis=1)
        targets = rewards + self.gamma * (1 - dones) * next_q
        loss = self.online.train_batch(states, actions, targets, lr=self.lr)
        self.grad_steps += 1
        if self.grad_steps % self.target_sync == 0:
            self.target = self.online.clone()
        return loss

    @staticmethod
    def epsilon_at(episode: int, start: float = 1.0, end: float = 0.05,
                   decay_episodes: int = 600) -> float:
        if episode < 0 or decay_episodes <= 0 \
                or not (0 < end <= start <= 1):
            raise ValueError("episode/decay/start/end are out of range")
        frac = min(1.0, episode / decay_episodes)
        return start * (end / start) ** frac
