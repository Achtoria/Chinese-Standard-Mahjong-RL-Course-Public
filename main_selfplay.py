import os
from datetime import datetime
import time

import numpy as np
import torch
import wandb

from src import algo, utils
from src.arguments import get_args
from src.envs import make_vec_envs
from src.model import Policy
from src.storage import RolloutStorage
from evaluator import Evaluator


def flatten_multiplayers(x): 
    """
    Flatten a tensor of shape (num_envs, num_players, *shape) into a tensor of shape (num_envs * num_players, *shape)
    Args:
        x: torch.Tensor or numpy.ndarray of shape (num_envs, num_players, *shape)
    Returns:
        torch.Tensor of shape (num_envs * num_players, *shape)
    """
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x)
    num_envs, num_players, *shape = x.shape
    return x.view(num_envs * num_players, *shape)

def main():
    args = get_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    if args.cuda and torch.cuda.is_available() and args.cuda_deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    torch.set_num_threads(1)
    sample_device = torch.device(args.sample_device)
    train_device_ids = None 
    if args.train_device_ids is not None:
        train_device_ids = args.train_device_ids.split(',')
        train_device_ids = [torch.device(f"cuda:{id}") for id in train_device_ids]
        print(f"Training on devices: {train_device_ids}")

    envs = make_vec_envs(args.seed, args.num_processes)

    actor_critic = Policy(
        envs.observation_space["observation"].shape[1:],
        envs.action_space,
    )
    expert = Policy(
        envs.observation_space["observation"].shape[1:],
        envs.action_space, 
    )
    if args.ckpt_start_path is not None:
        state_dict = torch.load(args.ckpt_start_path)
        actor_critic.base.load_state_dict(state_dict['model_state_dict'])
        expert.base.load_state_dict(state_dict['model_state_dict'])
    actor_critic.to(sample_device)
    expert.to(sample_device)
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
        kl_coef=args.kl_coef,
        lr=args.lr,
        eps=args.eps,
        max_grad_norm=args.max_grad_norm, 
        warmup_steps=args.warmup_steps,
        device_ids=train_device_ids
    )

    rollouts = RolloutStorage(
        args.num_steps, args.num_processes * 4,
        envs.observation_space["observation"].shape[1:], envs.action_space
    )

    id = np.random.choice(4, args.num_processes)
    obs = envs.reset()
    print(obs["observation"].shape)
    # [num_envs, 4, *shape] -> [num_envs * 4, *shape]
    obs_train = flatten_multiplayers(obs["observation"])
    # [num_envs, 4, action_space.n] -> [num_envs * 4, action_space.n]
    action_mask_train = flatten_multiplayers(obs["action_mask"])
    rollouts.obs[0].copy_(obs_train)
    rollouts.action_masks[0].copy_(action_mask_train)
    rollouts.to(sample_device)

    start_time = datetime.now()
    start_time = time.strftime("%Y-%m-%d-%H-%M-%S")
    save_path = os.path.join(args.save_dir, args.algo)
    save_path = os.path.join(save_path, start_time)
    try:
        os.makedirs(save_path)
    except OSError:
        pass
    wandb.init(
        project="Chinese-Standard-Mahjong",
        name=start_time,
        dir=save_path,
        config=vars(args)
    )    

    start = time.time()
    num_updates = int(args.num_env_steps) // args.num_steps // args.num_processes // 4
    evaluator = Evaluator(expert, sample_device)
    for iteration in range(num_updates):
        if args.use_linear_lr_decay:
            # decrease learning rate linearly
            utils.update_linear_schedule(
                agent.optimizer, iteration, num_updates,
                agent.optimizer.lr if args.algo == "acktr" else args.lr
            )

        for step in range(args.num_steps):
            # Sample actions
            with torch.no_grad():
                value, action, action_log_prob = actor_critic.act(
                    rollouts.obs[step], action_mask=rollouts.action_masks[step]
                )
                action_per_envs = action.view(args.num_processes, 4).cpu().numpy() 

            obs, reward, done, infos = envs.step(action_per_envs)

            if step % 100 == 0:
                for i, done_ in enumerate(done) : 
                    if done_ : 
                        print(step, reward[i])

            # If done then clean the history of observations.
            masks = torch.tensor(
                [[0] if done_ else [1] for done_ in done], dtype=torch.uint8
            ).repeat(4, 1) # [num_processes] -> [num_processes * 4]
            bad_masks = torch.tensor(
                [[0] if 'bad_transition' in info.keys() else [1] for info in infos], dtype=torch.uint8
            ).repeat(4, 1) # [num_processes] -> [num_processes * 4]

            # [num_envs, 4, *shape] -> [num_envs * 4, *shape]
            obs_train = flatten_multiplayers(obs["observation"]) 
            # [num_envs, 4, action_space.n] -> [num_envs * 4, action_space.n]
            action_mask_train = flatten_multiplayers(obs["action_mask"])
            action = action.unsqueeze(-1) # [num_envs * 4, 1]
            action_log_prob = action_log_prob.unsqueeze(-1) # [num_envs * 4, 1]
            # [num_envs, 4] -> [num_envs * 4, 1]
            reward_train = flatten_multiplayers(reward).unsqueeze(-1) 
            rollouts.insert(
                obs_train, action, action_mask_train,
                action_log_prob, value, reward_train, masks, bad_masks
            )

        with torch.no_grad():
            next_value = actor_critic.get_value(
                rollouts.obs[-1], action_mask=rollouts.action_masks[-1]
            ).detach()

        rollouts.compute_returns(next_value, args.use_gae, args.gamma, args.gae_lambda)

        value_loss, action_loss, dist_entropy, kl_loss = agent.update(rollouts)

        rollouts.after_update()

        total_num_steps = (iteration + 1) * args.num_processes * args.num_steps * 4
        end = time.time()
        log_dict = {
            "Training/FPS": int(total_num_steps / (end - start)),
            "Training/Updates": iteration,
            "Training/Total Timesteps": total_num_steps,
            'Loss/Policy Loss': action_loss,
            'Loss/Value Loss': value_loss,
            'Loss/dist_entropy': dist_entropy,
            'Loss/kl_loss': kl_loss,
        }
        # We need to modify the log function to log the evaluation
        if iteration % (args.eval_interval // args.num_processes // args.num_steps // 4) == 0:
            evaluator.fit_from_model(actor_critic, sample_device)
            average_success_rate, average_reward = evaluator.evaluate(args.eval_num_steps)

            log_dict.update({
                'Evaluation/Average Success Rate': average_success_rate,
                'Evaluation/Average Reward': average_reward
            })

            # save the checkpoint after every evaluation 
            if (iteration % (args.save_interval // args.num_processes // args.num_steps // 4) == 0 \
                or iteration == num_updates - 1) and args.save_dir != "":
                torch.save(actor_critic.base.state_dict(), 
                        os.path.join(save_path, f"{args.env_name}_{iteration}_{average_success_rate:.2f}_{average_reward:.2f}.pt"))

        wandb.log(log_dict, step=total_num_steps)

    wandb.finish()

if __name__ == "__main__":
    main()
