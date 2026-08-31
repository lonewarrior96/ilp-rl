"""Reference PPO baseline via stable-baselines3 (Raffin et al., 2021).

Uses the library's documented default PPO configuration (MlpPolicy,
n_steps=2048, batch 64, lr 3e-4, gamma 0.99, GAE lambda 0.95, clip 0.2,
10 epochs) -- the reference configuration of Raffin et al. (2021) and the
starting point of the RL Baselines3 Zoo's gridworld configs. Serves as
the independently-implemented check on the hand-rolled NumPy PPO: a
skeptic can attribute non-convergence to the task budget, not to our
implementation.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .envs import ACTIONS, GridMaze, make_env


class GymGridEnv(gym.Env):
    """gymnasium wrapper: one-hot position + has_key bit, Discrete(4)."""

    def __init__(self, env_name: str, seed: int = 0):
        super().__init__()
        self.inner: GridMaze = make_env(env_name, seed=seed)
        self.dim = self.inner.width * self.inner.height + 1
        self.observation_space = spaces.Box(0.0, 1.0, shape=(self.dim,),
                                            dtype=np.float32)
        self.action_space = spaces.Discrete(len(ACTIONS))

    def _enc(self, s):
        x = np.zeros(self.dim, dtype=np.float32)
        x[s.y * self.inner.width + s.x] = 1.0
        x[-1] = float(s.has_key)
        return x

    def reset(self, *, seed=None, options=None):
        s = self.inner.reset()
        return self._enc(s), {}

    def step(self, action):
        s2, r, done, truncated = self.inner.step(ACTIONS[int(action)])
        return self._enc(s2), r, done, truncated, {}


class SB3PPOAgent:
    """Adapter with the same run(episodes) interface as the other agents.
    Trains for episodes * max_steps environment steps (the same
    interaction budget) and reports per-episode returns."""

    def __init__(self, env_name_or_env, seed: int = 0, **_ignored):
        # run_agent passes a GridMaze; recover the env name for a fresh
        # wrapped copy so SB3 controls resets itself
        if isinstance(env_name_or_env, GridMaze):
            self.env_name = env_name_or_env.name
        else:
            self.env_name = env_name_or_env
        self.seed = seed

    def run(self, episodes: int = 100):
        import time
        from stable_baselines3 import PPO
        from stable_baselines3.common.monitor import Monitor

        genv = Monitor(GymGridEnv(self.env_name, seed=self.seed))
        budget = episodes * genv.env.inner.max_steps
        model = PPO("MlpPolicy", genv, seed=self.seed, verbose=0)
        t0 = time.perf_counter()
        model.learn(total_timesteps=budget)
        wall = time.perf_counter() - t0

        rewards = list(genv.get_episode_rewards())
        lengths = list(genv.get_episode_lengths())
        # normalise to exactly `episodes` entries: pad unfinished budget
        # with truncation-equivalent returns, trim overshoot
        floor = -float(genv.env.inner.max_steps)
        while len(rewards) < episodes:
            rewards.append(floor)
            lengths.append(genv.env.inner.max_steps)
        rewards, lengths = rewards[:episodes], lengths[:episodes]
        self.episode_times = [wall / episodes] * episodes
        return rewards, lengths
