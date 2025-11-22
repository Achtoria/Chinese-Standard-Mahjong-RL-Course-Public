import copy
import glob
import os
from datetime import datetime
import time
from collections import deque

import gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from a2c_ppo_acktr import algo, utils
from a2c_ppo_acktr.arguments import get_args
from a2c_ppo_acktr.envs import make_vec_envs
from a2c_ppo_acktr.model import Policy
from a2c_ppo_acktr.storage import RolloutStorage
from a2c_ppo_acktr.env import MahjongGBEnv
from a2c_ppo_acktr.feature import FeatureAgent

from torch.utils.tensorboard import SummaryWriter

agent_names = ['player_%d' % i for i in range(1, 5)]

def multi2single (obs, id, device) : 
    # print(obs["action_mask"][:, :, -1].sum(axis = 1))
    observation = [obs["observation"][i][id[i]] for i in range(id.shape[0])]
    action_mask = [obs["action_mask"][i][id[i]] for i in range(id.shape[0])]
    observation = torch.tensor(np.array(observation), dtype = torch.float).to(device)
    action_mask = torch.tensor(np.array(action_mask), dtype = torch.float).to(device)
    return observation, action_mask

def load_model (model, model_path, device) : 
    state_dict = torch.load(model_path)
    model.base.load_state_dict(state_dict)
    model.to(device)
    model.train(False)


def main():
    args = get_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    if args.cuda and torch.cuda.is_available() and args.cuda_deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    log_dir = os.path.expanduser(args.log_dir)
    start_time = datetime.now()
    start_time = time.strftime("%Y-%m-%d-%H-%M-%S")
    log_dir = os.path.join(log_dir, start_time)
    eval_log_dir = log_dir + "_eval"
    '''
    os.makedirs(eval_log_dir, exist_ok = True)
    '''
    utils.cleanup_log_dir(log_dir)
    utils.cleanup_log_dir(eval_log_dir)

    torch.set_num_threads(1)
    device = torch.device("cuda:0" if args.cuda else "cpu")

    envs = make_vec_envs(args.env_name, args.seed, args.num_processes,
                         args.gamma, args.log_dir, device, False)

    actor_critic = [Policy(
        envs.observation_space["observation"].shape[1:],
        envs.action_space,
        base_kwargs={'recurrent': args.recurrent_policy}) for _ in range(4)] 
    pt_files = []
    
    search_path = "./trained_models"
    for dirpath, dirnames, filenames in os.walk(search_path):
        for filename in filenames:
            if filename.endswith('.pt'):
                full_path = os.path.join(dirpath, filename)
                pt_files.append(full_path)
    scores = np.zeros(len(pt_files))
    eval_num = np.ones(len(pt_files)) * 1e-5
    print(pt_files)

    rollouts = RolloutStorage(args.num_steps, args.num_processes * 4,
                              envs.observation_space["observation"].shape[1:], envs.action_space,
                              actor_critic[0].recurrent_hidden_state_size)

    id = np.random.choice(4, args.num_processes)

    num_updates = 2000
    for iteration in range(num_updates):
        obs = envs.reset()
        obs_train, action_mask_train = [], []
        for j in range(4) : 
            id = np.ones(args.num_processes, dtype=np.int32) * j
            _obs_train, _action_mask_train = multi2single(obs, id, device)
            obs_train.append(_obs_train)
            action_mask_train.append(_action_mask_train)
        obs_train = torch.cat(obs_train, dim = 0)
        action_mask_train = torch.cat(action_mask_train, dim = 0)
        rollouts.obs[0].copy_(obs_train)
        rollouts.action_masks[0].copy_(action_mask_train)
        rollouts.to(device)
        id_list = np.random.choice(len(pt_files), 4, replace=False)
        for j in range(4) : 
            load_model(actor_critic[j], pt_files[id_list[j]], device)

        for step in range(args.num_steps):
            action_dict = [{} for _ in range(args.num_processes)]
            with torch.no_grad():
                for j in range(4) : 
                    value, action, action_log_prob, recurrent_hidden_states = actor_critic[j].act(
                        rollouts.obs[step][j * args.num_processes : (j + 1) * args.num_processes], 
                        rollouts.recurrent_hidden_states[step][j * args.num_processes : (j + 1) * args.num_processes],
                        rollouts.masks[step][j * args.num_processes : (j + 1) * args.num_processes], 
                        action_mask=rollouts.action_masks[step][j * args.num_processes : (j + 1) * args.num_processes])
                    for i in range(args.num_processes) : 
                        action_dict[i][agent_names[j]] = int(action[i].item())

            obs, reward, done, infos = envs.step(action_dict)

            for i, done_ in enumerate(done) : 
                if done_ : 
                    for j in range(4) : 
                        eval_num[id_list[j]] += 1
                        scores[id_list[j]] += reward[i][agent_names[j]]
                    print(step, reward[i], reward[i][agent_names[0]])

            # If done then clean the history of observations.
            masks = torch.FloatTensor(
                [[0.0] if done_ else [1.0] for done_ in done]).repeat(4, 1)
            bad_masks = torch.FloatTensor(
                [[0.0] if 'bad_transition' in info.keys() else [1.0]
                 for info in infos]).repeat(4, 1)

            obs_train, action_mask_train = [], []
            for j in range(4) : 
                id = np.ones(args.num_processes, dtype=np.int32) * j
                _obs_train, _action_mask_train = multi2single(obs, id, device)
                obs_train.append(_obs_train)
                action_mask_train.append(_action_mask_train)
            obs_train = torch.cat(obs_train, dim = 0)
            action_mask_train = torch.cat(action_mask_train, dim = 0)
            reward_train = torch.tensor([reward[i][agent_names[j]] for j in range(4) for i in range(args.num_processes)], dtype = torch.float).to(device)
            action = action.repeat(4).unsqueeze(-1)
            action_log_prob = action_log_prob.repeat(4).unsqueeze(-1)
            recurrent_hidden_states = recurrent_hidden_states.repeat(4, 1)
            value = value.repeat(4, 1)
            reward_train = reward_train.unsqueeze(-1)
            rollouts.insert(obs_train, recurrent_hidden_states, action, action_mask_train,
                            action_log_prob, value, reward_train, masks, bad_masks)


        if iteration % args.log_interval == 0 :
            print(f"cur iteration : {iteration}")
            zipped_data = zip(pt_files, (scores / eval_num).tolist())
            sorted_model = sorted(zipped_data, key=lambda item: item[1], reverse=True)
            print(*sorted_model, sep='\n')

    zipped_data = zip(pt_files, (scores / eval_num).tolist())
    sorted_model = sorted(zipped_data, key=lambda item: item[1], reverse=True)
    print(*sorted_model, sep='\n')

if __name__ == "__main__":
    main()
