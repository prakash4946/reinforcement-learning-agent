
import unittest
import numpy as np

from src.agent import DQNAgent, QNetwork, ReplayBuffer
from src.env import GOAL, GridWorld


class TestEnv(unittest.TestCase):
    def test_goal_reward_and_termination(self):
        env = GridWorld(seed=0)
        env.reset()
        env.pos = (4, 3)
        _, reward, done = env.step(3)  # right into goal
        self.assertEqual((reward, done), (1.0, True))
        self.assertEqual(env.pos, GOAL)

    def test_trap_and_wall_and_obstacle(self):
        env = GridWorld(seed=0)
        env.reset(); env.pos = (1, 2)
        _, reward, done = env.step(3)  # right into trap (1,3)
        self.assertEqual((reward, done), (-1.0, True))
        env.reset(); env.pos = (0, 0)
        env.step(0)  # up into wall: stays
        self.assertEqual(env.pos, (0, 0))
        env.reset(); env.pos = (2, 1)
        env.step(3)  # right into obstacle (2,2): stays
        self.assertEqual(env.pos, (2, 1))

    def test_reset_is_seeded_and_one_hot(self):
        env = GridWorld()
        a, b = env.reset(seed=42), env.reset(seed=42)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a.sum(), 1.0)
        self.assertEqual(len(a), 25)


class TestAgent(unittest.TestCase):
    def test_replay_buffer_sample_shapes(self):
        buf = ReplayBuffer(capacity=10)
        rng = np.random.default_rng(0)
        for _ in range(10):
            buf.push(np.zeros(25), 1, 0.5, np.ones(25), False)
        states, actions, rewards, next_states, dones = buf.sample(4, rng)
        self.assertEqual(states.shape, (4, 25))
        self.assertEqual(actions.shape, (4,))

    def test_qnetwork_output_shape_and_learning_step(self):
        net = QNetwork()
        states = np.eye(25, dtype=float)[:8]
        self.assertEqual(net.predict(states).shape, (8, 4))
        before = net.W3.copy()
        loss = net.train_batch(states, np.zeros(8, int), np.ones(8))
        self.assertTrue(np.isfinite(loss))
        self.assertFalse(np.allclose(before, net.W3))

    def test_epsilon_schedule_and_target_sync(self):
        self.assertAlmostEqual(DQNAgent.epsilon_at(0), 1.0)
        self.assertAlmostEqual(DQNAgent.epsilon_at(600), 0.05)
        self.assertAlmostEqual(DQNAgent.epsilon_at(5000), 0.05)
        agent = DQNAgent(batch=4, target_sync=2)
        state = np.zeros(25); state[0] = 1
        for _ in range(5):  # 2 gradient steps -> target syncs on the 2nd
            agent.observe(state, 0, 0.0, state, False)
        np.testing.assert_array_equal(agent.target.W1, agent.online.W1)


class TestInputValidation(unittest.TestCase):
    def test_negative_or_out_of_range_action_rejected(self):
        env = GridWorld(seed=0)
        env.reset()
        for action in (-1, 4, 1.5, "left"):
            with self.assertRaisesRegex(ValueError, "action"):
                env.step(action)

    def test_network_and_buffer_bounds(self):
        with self.assertRaises(ValueError):
            QNetwork(hidden=10**9)
        with self.assertRaises(ValueError):
            ReplayBuffer(capacity=0)
        with self.assertRaisesRegex(ValueError, "empty"):
            ReplayBuffer(capacity=4).sample(2, np.random.default_rng(0))
        net = QNetwork()
        with self.assertRaisesRegex(ValueError, "states"):
            net.predict(np.zeros((2, 10)))
        with self.assertRaises(ValueError):
            net.train_batch(np.zeros((2, 25)), np.array([0, 99]),
                            np.zeros(2))

    def test_agent_hyperparameter_bounds(self):
        with self.assertRaises(ValueError):
            DQNAgent(gamma=2.0)
        with self.assertRaises(ValueError):
            DQNAgent(batch=0)
        agent = DQNAgent()
        with self.assertRaisesRegex(ValueError, "epsilon"):
            agent.act(np.zeros(25), epsilon=2.0)


if __name__ == "__main__":
    unittest.main()
