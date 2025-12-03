import os
from datetime import datetime
import time

import numpy as np
import torch
import wandb
from tqdm import tqdm

from src import algo, utils
from src.arguments import get_args
from src.envs import make_vec_envs
from src.model import Policy
from src.storage import RolloutStorage
from evaluator import Evaluator, ModelPool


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
    envs_eval = make_vec_envs(args.seed, args.num_processes)

    rollouts = RolloutStorage(
        args.num_steps, args.num_processes * 4,
        envs.observation_space["observation"].shape[1:], envs.action_space
    )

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
    
    actor_critic = Policy(
        envs.observation_space["observation"].shape[1:],
        envs.action_space,
        temp_start=args.temperature_start,
        temp_decay_steps=args.temperature_decay_steps,
    )
    expert = Policy(
        envs.observation_space["observation"].shape[1:],
        envs.action_space, 
        temp_start=1.0, # stable temperature for expert policy
        temp_decay_steps=0, 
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
        num_updates,
        args.value_loss_coef,
        args.entropy_coef,
        kl_coef=args.kl_coef,
        kl_target_start=args.kl_target_start,
        kl_target_end=args.kl_target_end,
        lr=args.lr,
        eps=args.eps,
        max_grad_norm=args.max_grad_norm, 
        warmup_steps=args.warmup_steps,
        device_ids=train_device_ids
    )
    
    initial_checkpoint_path = os.path.join(save_path, "initial_expert.pt")
    torch.save(expert.base.state_dict(), initial_checkpoint_path)
    
    model_pool = ModelPool(
        initial_checkpoint_path,
        envs.observation_space["observation"].shape[1:],
        envs.action_space,
        sample_device
    )
    evaluator = Evaluator(envs_eval, model_pool, sample_device)
    for iteration in tqdm(range(num_updates), desc="Training Progress"):
        log_dict = {}
        # Rollout phase: collect experience with progress bar
        for step in tqdm(range(args.num_steps), desc=f"Sampling (Iter {iteration})", leave=False, unit="steps"):
            # Sample actions
            with torch.no_grad():
                value, action, action_log_prob = actor_critic.act(
                    rollouts.obs[step], action_mask=rollouts.action_masks[step]
                )
                action_per_envs = action.view(args.num_processes, 4).cpu().numpy() 

            obs, reward, done, infos = envs.step(action_per_envs)

            # if step % 100 == 0:
            #     for i, done_ in enumerate(done) : 
            #         if done_ : 
            #             print(step, reward[i])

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
            'Training/KL Coef': agent.kl_coef,
            'Training/KL Target': agent.kl_target,
            'Training/LR': agent.lr_scheduler.get_last_lr()[0],
            'Training/Temperature': actor_critic.temp,
            'Loss/Policy Loss': action_loss,
            'Loss/Value Loss': value_loss,
            'Loss/dist_entropy': dist_entropy,
            'Loss/kl_loss': kl_loss,
        }
        if iteration % (args.eval_interval // args.num_processes // args.num_steps // 4) == 0:
            evaluator.fit_from_model(actor_critic, sample_device)
            eval_results = evaluator.evaluate(args.eval_episodes)
            log_dict.update(eval_results)
            
            eval_elo = eval_results.get('Eval/elo', 0.0)
            max_pool_elo = model_pool.get_max_elo()
            
            if eval_elo > max_pool_elo:
                checkpoint_path = os.path.join(
                    save_path, 
                    f"model_pool_{iteration}_{eval_elo:.0f}.pt"
                )
                torch.save(actor_critic.base.state_dict(), checkpoint_path)
                model_id = model_pool.add_model(checkpoint_path, eval_elo)
                log_dict['ModelPool/size'] = len(model_pool.checkpoint_paths)
                log_dict['ModelPool/max_elo'] = model_pool.get_max_elo()
                log_dict['ModelPool/avg_elo'] = model_pool.get_avg_elo()
                print(f"Added model to pool with ELO {eval_elo:.2f} (pool max: {max_pool_elo:.2f})")

            if (iteration % (args.save_interval // args.num_processes // args.num_steps // 4) == 0 \
                or iteration == num_updates - 1) and args.save_dir != "":
                avg_win_rate = eval_results.get('Eval/avg_win_rate', 0.0)
                avg_reward = eval_results.get('Eval/avg_reward', 0.0)
                torch.save(actor_critic.base.state_dict(), 
                        os.path.join(save_path, f"{args.env_name}_{iteration}_{avg_win_rate:.2f}_{avg_reward:.2f}.pt"))

        actor_critic.update_temp()
        wandb.log(log_dict, step=total_num_steps)

    wandb.finish()

if __name__ == "__main__":
    main()
