import gymnasium as gym
import numpy as np
import random
from stable_baselines3.common.vec_env import (DummyVecEnv, SubprocVecEnv, VecEnv)
from tianshou.env import ShmemVectorEnv
from src.env import MahjongGBEnv


def make_env():
    def _thunk():
        env = MahjongGBEnv()
        env = RandomSeatWrapper(env)
        return env
    return _thunk

def make_vec_envs(seed, num_processes):
    envs = [make_env() for i in range(num_processes)]
    if len(envs) > 1:
        envs = SubprocVecEnv(envs)
        # envs = ShmemVectorEnv(envs)
    else:
        envs = DummyVecEnv(envs)

    envs.seed(seed)
    return envs


class RandomSeatWrapper(gym.Wrapper):
    """
    Wrapper that randomly permutes player seat positions based on seed.
    
    This wrapper allows different players to randomly become the dealer (East player)
    in each episode, making it easier to randomly include baseline strategies.
    
    The mapping is: player i observes what the original environment's player permutation[i] sees.
    """
    
    def __init__(self, env):
        super().__init__(env)
        self.permutation = None  # Maps wrapper player index -> original env player index
        self.inverse_permutation = None  # Maps original env player index -> wrapper player index
        self.seed = None
    
    def seed(self, seed=None):
        """Set the seed for random permutation generation."""
        self.seed = seed
        # Also pass seed to underlying environment
        if hasattr(self.env, 'seed'):
            return self.env.seed(seed)
        return None
    
    def reset(self, seed=None, options=None):
        # Use seed from parameter or from self.seed (set by .seed() method)
        if seed is None:
            seed = self.seed
        
        # Generate random permutation based on seed
        if seed is not None:
            rng = random.Random(seed)
            # Use a derived seed for permutation to ensure different episodes get different permutations
            perm_seed = rng.randint(0, 2**31 - 1)
        else:
            rng = random.Random()
            perm_seed = rng.randint(0, 2**31 - 1)
        
        # Generate a random permutation of [0, 1, 2, 3]
        self.seed = perm_seed
        perm_rng = random.Random(perm_seed)
        self.permutation = list(range(4))
        perm_rng.shuffle(self.permutation)
        
        # Create inverse permutation for action mapping
        self.inverse_permutation = [0] * 4
        for i in range(4):
            self.inverse_permutation[self.permutation[i]] = i
        
        # Reset the underlying environment
        obs, info = self.env.reset(seed=seed, options=options)
        
        # Permute observations according to the mapping
        obs = self._permute_obs(obs)
        info = self._permute_info(info)
        
        return obs, info
    
    def step(self, action_np):
        # action_np is a numpy array of shape (4,)
        # We need to map it to the original environment's player permutation
        original_action_np = action_np[self.inverse_permutation]
        
        # Step the underlying environment
        obs, reward, done, truncated, info = self.env.step(original_action_np)
        
        # Permute observations and rewards according to the mapping
        obs = self._permute_obs(obs)
        reward = self._permute_reward(reward)
        info = self._permute_info(info)
        
        return obs, reward, done, truncated, info
    
    def _permute_obs(self, obs):
        """Permute observations: obs[i] = original_obs[permutation[i]]"""
        if isinstance(obs, dict):
            permuted_obs = {}
            for key, value in obs.items():
                if isinstance(value, np.ndarray) and value.shape[0] == 4:
                    # First dimension is player index
                    permuted_obs[key] = value[self.permutation].copy()
                else:
                    permuted_obs[key] = value
            return permuted_obs
        elif isinstance(obs, np.ndarray) and obs.shape[0] == 4:
            return obs[self.permutation].copy()
        else:
            raise ValueError(f"Invalid observation type: {type(obs)}")
    
    def _permute_reward(self, reward):
        """Permute rewards: reward[i] = original_reward[permutation[i]]"""
        if isinstance(reward, np.ndarray) and len(reward) == 4:
            return reward[self.permutation].copy()
        elif isinstance(reward, (list, tuple)) and len(reward) == 4:
            return [reward[self.permutation[i]] for i in range(4)]
        else:
            raise ValueError(f"Invalid reward type: {type(reward)}")
    
    def _permute_info(self, info):
        """Permute info dictionary keys"""
        if isinstance(info, dict):
            permuted_info = {}
            # If info has integer keys (0-3), permute them
            if all(isinstance(k, int) and 0 <= k < 4 for k in info.keys()):
                for i in range(4):
                    original_idx = self.permutation[i]
                    if original_idx in info:
                        permuted_info[i] = info[original_idx]
            else:
                # Otherwise, keep as is
                permuted_info = info
            return permuted_info
        else:
            raise ValueError(f"Invalid info type: {type(info)}")

