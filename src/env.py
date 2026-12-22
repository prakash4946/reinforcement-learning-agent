
"""Custom gridworld environment (no gym dependency).

5x5 grid. The agent starts at a random free cell each episode, must reach
the goal at (4, 4) (+1), avoids two trap cells (-1, terminal) and two
obstacle cells (impassable). Every step costs -0.02, so efficient paths
score higher. Episodes end at the goal/trap or after 50 steps. Random
starts force the agent to learn a policy for the whole grid rather than
memorising one path. State is a one-hot encoding of the cell (dim 25).
"""
from __future__ import annotations
import numpy as np

GRID = 5
GOAL = (4, 4)
TRAPS = {(1, 3), (3, 1)}
OBSTACLES = {(2, 2), (1, 1)}
ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right
MAX_STEPS = 50
STEP_PENALTY = -0.02


class GridWorld:
    n_actions = 4
    state_dim = GRID * GRID

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.pos = (0, 0)
        self.steps = 0

    def _free_cells(self):
        return [(r, c) for r in range(GRID) for c in range(GRID)
                if (r, c) not in OBSTACLES | TRAPS | {GOAL}]

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        cells = self._free_cells()
        self.pos = cells[int(self.rng.integers(len(cells)))]
        self.steps = 0
        return self._obs()

    def _obs(self) -> np.ndarray:
        obs = np.zeros(self.state_dim, dtype=np.float32)
        obs[self.pos[0] * GRID + self.pos[1]] = 1.0
        return obs

    def step(self, action: int):
        # Reject out-of-range actions explicitly: a negative index would
        # otherwise silently wrap to a different action.
        if (not isinstance(action, (int, np.integer))
                or isinstance(action, bool)
                or not 0 <= int(action) < len(ACTIONS)):
            raise ValueError(f"action must be an integer in [0, {len(ACTIONS)})")
        dr, dc = ACTIONS[int(action)]
        nxt = (self.pos[0] + dr, self.pos[1] + dc)
        if (0 <= nxt[0] < GRID and 0 <= nxt[1] < GRID
                and nxt not in OBSTACLES):
            self.pos = nxt
        self.steps += 1
        if self.pos == GOAL:
            return self._obs(), 1.0, True
        if self.pos in TRAPS:
            return self._obs(), -1.0, True
        if self.steps >= MAX_STEPS:
            return self._obs(), STEP_PENALTY, True
        return self._obs(), STEP_PENALTY, False
