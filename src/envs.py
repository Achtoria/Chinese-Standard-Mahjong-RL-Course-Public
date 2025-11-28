from stable_baselines3.common.vec_env import (DummyVecEnv, SubprocVecEnv, VecEnv)
from tianshou.env import ShmemVectorEnv
from src.env import MahjongGBEnv


def make_env():
    def _thunk():
        env = MahjongGBEnv()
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

