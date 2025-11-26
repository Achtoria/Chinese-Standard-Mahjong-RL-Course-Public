from stable_baselines3.common.vec_env import (DummyVecEnv, SubprocVecEnv)
from src.env import MahjongGBEnv

def make_env(seed, rank):
    def _thunk():
        return MahjongGBEnv(seed)
    return _thunk

def make_vec_envs(seed, num_processes):
    envs = [make_env(seed + i, i) for i in range(num_processes)]
    if len(envs) > 1:
        envs = SubprocVecEnv(envs)
    else:
        envs = DummyVecEnv(envs)

    return envs

