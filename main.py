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

    actor_critic = Policy(
        envs.observation_space["observation"].shape[1:],
        envs.action_space,
        base_kwargs={'recurrent': args.recurrent_policy})
    expert = Policy(
        envs.observation_space["observation"].shape[1:],
        envs.action_space, 
        base_kwargs={'recurrent': args.recurrent_policy})
    state_dict = torch.load(args.ckpt_start_path)
    actor_critic.base.load_state_dict(state_dict['model_state_dict'])
    expert.base.load_state_dict(state_dict['model_state_dict'])
    actor_critic.to(device)
    expert.to(device)
    expert.train(False)
    for param in expert.parameters() : 
        param.requires_grad = False

    
    agent = algo.PPO(
        actor_critic,
        expert, 
        args.clip_param,
        args.ppo_epoch,
        args.num_mini_batch,
        args.value_loss_coef,
        args.entropy_coef,
        lr=args.lr,
        eps=args.eps,
        max_grad_norm=args.max_grad_norm)

    rollouts = RolloutStorage(args.num_steps, args.num_processes,
                              envs.observation_space["observation"].shape[1:], envs.action_space,
                              actor_critic.recurrent_hidden_state_size)

    id = np.random.choice(4, args.num_processes)
    obs = envs.reset()
    obs_train, action_mask_train = multi2single(obs, id, device)
    rollouts.obs[0].copy_(obs_train)
    rollouts.action_masks[0].copy_(action_mask_train)
    rollouts.to(device)

    episode_rewards = deque(maxlen=30)
    save_path = os.path.join(args.save_dir, args.algo)
    save_path = os.path.join(save_path, start_time)
    try:
        os.makedirs(save_path)
    except OSError:
        pass
    writer = SummaryWriter(log_dir = save_path)    

    start = time.time()
    num_updates = int(
        args.num_env_steps) // args.num_steps // args.num_processes
    for iteration in range(num_updates):

        if args.use_linear_lr_decay:
            # decrease learning rate linearly
            utils.update_linear_schedule(
                agent.optimizer, iteration, num_updates,
                agent.optimizer.lr if args.algo == "acktr" else args.lr)

        for step in range(args.num_steps):
            # Sample actions
            action_dict = [{} for _ in range(args.num_processes)]
            with torch.no_grad():
                value, action, action_log_prob, recurrent_hidden_states = actor_critic.act(
                    rollouts.obs[step], rollouts.recurrent_hidden_states[step],
                    rollouts.masks[step], action_mask=rollouts.action_masks[step])
                # print(rollouts.action_masks[step])
                for i in range(action.shape[0]) : 
                    action_dict[i][agent_names[id[i]]] = int(action[i].item())
                observation = np.zeros((args.num_processes * 3, FeatureAgent.OBS_SIZE, 4, 9))
                action_mask = np.zeros((args.num_processes * 3, FeatureAgent.ACT_SIZE))
                k = 0 
                for i in range(args.num_processes) : 
                    for j in range(4) : 
                        if j != id[i] : 
                            observation[k] = obs["observation"][i][j]
                            action_mask[k] = obs["action_mask"][i][j]
                            k += 1
                # print(action_mask)
                observation = torch.tensor(observation, dtype = torch.float).to(device)
                action_mask = torch.tensor(action_mask, dtype = torch.float).to(device)
                _value, _action, _action_log_prob, _recurrent_hidden_states = expert.act(
                    observation, None, None, action_mask=action_mask
                )
                # print(_action.cpu())
                k = 0
                for i in range(args.num_processes) : 
                    for j in range(4) : 
                        if j != id[i] : 
                            action_dict[i][agent_names[j]] = int(_action[k].item())
                            k += 1

            # print(id)
            # print(action_dict)
            # print(obs["action_mask"][:, :, -1])
            # Obser reward and next obs
            obs, reward, done, infos = envs.step(action_dict)

            for i, done_ in enumerate(done) : 
                if done_ : 
                    print(step, reward[i], reward[i][agent_names[id[i]]])
                    episode_rewards.append(reward[i][agent_names[id[i]]])
                    id[i] = np.random.randint(0, 4)

            # If done then clean the history of observations.
            masks = torch.FloatTensor(
                [[0.0] if done_ else [1.0] for done_ in done])
            bad_masks = torch.FloatTensor(
                [[0.0] if 'bad_transition' in info.keys() else [1.0]
                 for info in infos])
            obs_train, action_mask_train = multi2single(obs, id, device)
            reward_train = torch.tensor([reward[i][agent_names[id[i]]] for i in range(args.num_processes)], dtype = torch.float).to(device)
            action = action.unsqueeze(-1)
            action_log_prob = action_log_prob.unsqueeze(-1)
            reward_train = reward_train.unsqueeze(-1)
            rollouts.insert(obs_train, recurrent_hidden_states, action, action_mask_train,
                            action_log_prob, value, reward_train, masks, bad_masks)

        with torch.no_grad():
            next_value = actor_critic.get_value(
                rollouts.obs[-1], rollouts.recurrent_hidden_states[-1],
                rollouts.masks[-1], action_mask=rollouts.action_masks[-1]).detach()

        rollouts.compute_returns(next_value, args.use_gae, args.gamma,
                                 args.gae_lambda, args.use_proper_time_limits)

        value_loss, action_loss, dist_entropy, kl_loss = agent.update(rollouts)

        rollouts.after_update()

        # save for every interval-th episode or for the last epoch
        if (iteration % args.save_interval == 0
                or iteration == num_updates - 1) and args.save_dir != "":

            torch.save(actor_critic.base.state_dict(), 
                       os.path.join(save_path, args.env_name + str(iteration) + ".pt"))

        if iteration % args.log_interval == 0 and len(episode_rewards) > 1:
            total_num_steps = (iteration + 1) * args.num_processes * args.num_steps
            end = time.time()
            print(f"Updates {iteration}, num timesteps {total_num_steps}, FPS {int(total_num_steps / (end - start))} \n"
                  f"Last {len(episode_rewards)} training episodes: mean/median reward {np.mean(episode_rewards):.1f}/{np.median(episode_rewards):.1f}, "
                  f"min/max reward {np.min(episode_rewards):.1f}/{np.max(episode_rewards):.1f}\n" 
                  f"dist_entropy : {dist_entropy}, value_loss : {value_loss}, action_loss : {action_loss}, kl_loss : {kl_loss}")
            writer.add_scalars('Final Reward', {'Average Reward' : np.mean(episode_rewards), 
                                                'Median Reward' : np.median(episode_rewards)}, total_num_steps)
            writer.add_scalars('Loss', {'Policy Loss' : action_loss, 
                                        'Value Loss' : value_loss, 
                                        'dist_entropy' : dist_entropy, 
                                        'kl_loss' : kl_loss}, total_num_steps)


if __name__ == "__main__":
    main()
