import os
from datetime import datetime
import time
from concurrent.futures import ThreadPoolExecutor
import copy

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


def check_and_process_eval_results(pending_eval_future, evaluator, model_pool, save_path, args, log_dict, num_updates):
    """
    Check if async evaluation is complete and process results.
    
    Args:
        pending_eval_future: Future object from async evaluation
        evaluator: Evaluator instance (needed to commit/clear buffer)
        model_pool: ModelPool instance
        save_path: Directory path for saving models
        args: Training arguments
        log_dict: Dictionary to update with evaluation results
        num_updates: Total number of training iterations
    
    Returns:
        pending_eval_future: None if processed, otherwise the original future
    """
    if pending_eval_future is None or not pending_eval_future.done():
        return pending_eval_future
    
    try:
        eval_results, eval_elo, eval_iteration = pending_eval_future.result()
        
        print(f"\nEvaluation completed for iteration {eval_iteration}")
        print(f"Eval ELO: {eval_elo:.2f}")
        
        # Update log_dict with eval results
        log_dict.update(eval_results)
        max_pool_elo = model_pool.get_max_elo()
        
        # Check if we should add model to pool
        should_add = (
            # eval_elo > max_pool_elo or 
            eval_iteration > 0 and 
            eval_iteration % (args.base_model_interval // args.total_steps_per_iteration) == 0
        )
        
        if should_add:
            checkpoint_path = os.path.join(
                save_path, 
                f"eval/temp_{eval_iteration}.pt"
            )
            # The checkpoint was already saved, just add to pool
            if os.path.exists(checkpoint_path):
                model_id = model_pool.add_model(checkpoint_path, eval_elo)
                print(f"Added model {model_id} to pool with ELO {eval_elo:.2f} (pool max: {max_pool_elo:.2f})")
                
                # Commit eval results to match history (convert -1 to model_id)
                evaluator.commit_eval_to_pool(model_id)
        else:
            # Model not added to pool, clear the buffer
            evaluator.clear_eval_buffer()
        
        # Log model pool statistics (after potentially adding new model)
        log_dict['ModelPool/size'] = len(model_pool.checkpoint_paths)
        log_dict['ModelPool/max_elo'] = model_pool.get_max_elo()
        log_dict['ModelPool/avg_elo'] = model_pool.get_avg_elo()
        
        # Log ELO scores for all models in the pool
        for model_idx in range(len(model_pool.checkpoint_paths)):
            log_dict[f'ModelPool/model_{model_idx}_elo'] = model_pool.elos[model_idx]
        
        # Save checkpoint if needed
        should_save = (
            eval_iteration % (args.save_interval // args.total_steps_per_iteration) == 0 or
            eval_iteration == num_updates - 1
        )
        
        if should_save and args.save_dir != "":
            avg_win_rate = eval_results.get('Eval/avg_win_rate', 0.0)
            avg_reward = eval_results.get('Eval/avg_reward', 0.0)
            final_checkpoint_path = os.path.join(
                save_path, 
                f"{args.env_name}_{eval_iteration}_{avg_win_rate:.2f}_{avg_reward:.2f}.pt"
            )
            eval_checkpoint_path = os.path.join(save_path, f'eval/temp_{eval_iteration}.pt')
            if os.path.exists(eval_checkpoint_path):
                import shutil
                shutil.copy2(eval_checkpoint_path, final_checkpoint_path)
        
        return None  # Clear the future
        
    except Exception as e:
        print(f"Evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def start_async_evaluation(actor_critic, evaluator, envs, save_path, iteration, args, eval_executor):
    """
    Start async evaluation if no evaluation is running.
    
    Args:
        actor_critic: Current actor-critic model
        evaluator: Evaluator instance
        envs: Environment (for getting observation/action space)
        save_path: Path to save checkpoints
        iteration: Current iteration number
        args: Arguments
        eval_executor: ThreadPoolExecutor for async execution
    
    Returns:
        tuple: (pending_eval_future, pending_eval_iteration)
    """
    # Create eval directory if not exists
    eval_dir = os.path.join(save_path, 'eval')
    os.makedirs(eval_dir, exist_ok=True)
    
    # Save current model snapshot for evaluation
    eval_checkpoint_path = os.path.join(save_path, f'eval/temp_{iteration}.pt')
    torch.save(actor_critic.base.state_dict(), eval_checkpoint_path)
    
    # Define async evaluation function
    def evaluate_async(checkpoint_path, eval_iteration, eval_device, observation_space, action_space, 
                      temperature_start, temperature_decay_steps, num_episodes):
        # Create a new model instance and load checkpoint
        eval_model = Policy(
            observation_space,
            action_space,
            temp_start=temperature_start,
            temp_decay_steps=temperature_decay_steps,
        )
        state_dict = torch.load(checkpoint_path, map_location='cpu')
        eval_model.base.load_state_dict(state_dict)
        eval_model.to(eval_device)
        eval_model.eval()
        
        # Run evaluation
        evaluator.fit_from_model(eval_model, eval_device)
        eval_results = evaluator.evaluate(num_episodes)
        eval_elo = eval_results.get('Eval/elo', 0.0)
        
        return eval_results, eval_elo, eval_iteration
    
    # Submit evaluation task
    future = eval_executor.submit(
        evaluate_async, 
        eval_checkpoint_path, 
        iteration,
        torch.device(args.eval_device),
        envs.observation_space["observation"].shape[1:],
        envs.action_space,
        args.temperature_start,
        args.temperature_decay_steps,
        args.eval_episodes
    )
    
    print(f"\nStarted async evaluation for iteration {iteration}")
    return future, iteration


def wait_for_final_evaluation(pending_eval_future, evaluator, model_pool, save_path, args):
    """
    Wait for the final evaluation to complete and process results.
    
    Args:
        pending_eval_future: Future object from async evaluation
        evaluator: Evaluator instance (needed to commit/clear buffer)
        model_pool: ModelPool instance
        save_path: Directory path for saving models
        args: Training arguments
    """
    if pending_eval_future is None:
        return
    
    print("\nWaiting for final evaluation to complete...")
    try:
        eval_results, eval_elo, eval_iteration = pending_eval_future.result()
        
        print(f"Final evaluation completed for iteration {eval_iteration}")
        print(f"Final Eval ELO: {eval_elo:.2f}")
        
        # Log final results
        final_log_dict = {}
        final_log_dict.update(eval_results)
        max_pool_elo = model_pool.get_max_elo()
        
        # Check if we should add model to pool
        should_add = (
            # eval_elo > max_pool_elo or 
            eval_iteration > 0 and 
            eval_iteration % (args.base_model_interval // args.total_steps_per_iteration) == 0
        )
        
        if should_add:
            checkpoint_path = os.path.join(
                save_path, 
                f"eval/temp_{eval_iteration}.pt"
            )
            if os.path.exists(checkpoint_path):
                model_id = model_pool.add_model(checkpoint_path, eval_elo)
                print(f"Added final model to pool with ELO {eval_elo:.2f} (pool max: {max_pool_elo:.2f})")
                
                # Commit eval results to match history
                evaluator.commit_eval_to_pool(model_id)
        else:
            # Model not added to pool, clear the buffer
            evaluator.clear_eval_buffer()
        
        # Log final model pool statistics
        final_log_dict['ModelPool/size'] = len(model_pool.checkpoint_paths)
        final_log_dict['ModelPool/max_elo'] = model_pool.get_max_elo()
        final_log_dict['ModelPool/avg_elo'] = model_pool.get_avg_elo()
        
        # Log ELO scores for all models
        for model_idx in range(len(model_pool.checkpoint_paths)):
            final_log_dict[f'ModelPool/model_{model_idx}_elo'] = model_pool.elos[model_idx]
        
        wandb.log(final_log_dict, step=(eval_iteration + 1) * args.total_steps_per_iteration)
        
        # Save final checkpoint if needed
        if args.save_dir != "":
            avg_win_rate = eval_results.get('Eval/avg_win_rate', 0.0)
            avg_reward = eval_results.get('Eval/avg_reward', 0.0)
            final_checkpoint_path = os.path.join(
                save_path, 
                f"{args.env_name}_final_{avg_win_rate:.2f}_{avg_reward:.2f}.pt"
            )
            eval_checkpoint_path = os.path.join(save_path, f'eval/temp_{eval_iteration}.pt')
            if os.path.exists(eval_checkpoint_path):
                import shutil
                shutil.copy2(eval_checkpoint_path, final_checkpoint_path)
                
    except Exception as e:
        print(f"Final evaluation failed: {e}")
        import traceback
        traceback.print_exc()

def main():
    args = get_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    if args.cuda and torch.cuda.is_available() and args.cuda_deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    torch.set_num_threads(1)
    sample_device = torch.device(args.sample_device)
    eval_device = torch.device(args.eval_device)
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
    
    # Calculate frequently used values
    args.total_steps_per_iteration = args.num_steps * args.num_processes * 4
    num_updates = int(args.num_env_steps) // args.total_steps_per_iteration
    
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
        if isinstance(state_dict, dict) and 'model_state_dict' in state_dict:
            actor_critic.base.load_state_dict(state_dict['model_state_dict'])
            expert.base.load_state_dict(state_dict['model_state_dict'])
        else:
            actor_critic.base.load_state_dict(state_dict)
            expert.base.load_state_dict(state_dict)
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
        args.entropy_target,
        args.entropy_coef_alpha,
        kl_coef=args.kl_coef,
        kl_target_start=args.kl_target_start,
        kl_target_end=args.kl_target_end,
        backbone_lr=args.backbone_lr,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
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
        eval_device
    )
    evaluator = Evaluator(envs_eval, model_pool, eval_device)
    
    # Create thread pool executor for async evaluation
    eval_executor = ThreadPoolExecutor(max_workers=1)
    pending_eval_future = None
    pending_eval_iteration = None
    
    for iteration in tqdm(range(num_updates), desc="Training Progress"):
        log_dict = {}
        
        # Check and process completed evaluation results
        pending_eval_future = check_and_process_eval_results(
            pending_eval_future, evaluator, model_pool, save_path, args, log_dict, num_updates
        )
        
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

        total_num_steps = (iteration + 1) * args.total_steps_per_iteration
        end = time.time()
        log_dict.update({
            "Training/FPS": int(total_num_steps / (end - start)),
            "Training/Updates": iteration,
            "Training/Total Timesteps": total_num_steps,
            'Training/Entropy Coef': agent.entropy_coef,
            'Training/KL Coef': agent.kl_coef,
            'Training/KL Target': agent.kl_target,
            'Training/LR': agent.lr_scheduler.get_last_lr()[0],
            'Training/Temperature': actor_critic.temp,
            'Loss/Policy Loss': action_loss,
            'Loss/Value Loss': value_loss,
            'Loss/dist_entropy': dist_entropy,
            'Loss/kl_loss': kl_loss,
        })
        
        # Start async evaluation if it's time and no evaluation is running
        if iteration % (args.eval_interval // args.total_steps_per_iteration) == 0 and pending_eval_future is None:
            pending_eval_future, pending_eval_iteration = start_async_evaluation(
                actor_critic, evaluator, envs, save_path, iteration, args, eval_executor
            )

        actor_critic.update_temp()
        wandb.log(log_dict, step=total_num_steps)
    
    # Wait for final evaluation to complete and process results
    wait_for_final_evaluation(pending_eval_future, evaluator, model_pool, save_path, args)
    
    # Shutdown executor
    eval_executor.shutdown(wait=True)
    print("Evaluation executor shut down")

    wandb.finish()

if __name__ == "__main__":
    main()
