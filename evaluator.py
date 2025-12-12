import torch
import numpy as np
import random
import copy
from collections import defaultdict
from src.model import Policy
from tqdm import tqdm


class ModelPool:
    def __init__(self, initial_checkpoint_path, obs_shape, action_space, device, initial_elo=1500.0):
        self.device = device
        self.obs_shape = obs_shape
        self.action_space = action_space
        self.checkpoint_paths = [initial_checkpoint_path]
        self.initial_elo = initial_elo
        self.elos = [initial_elo]  # Model 0 (SL model) anchored at initial_elo
        self.model_ids = [0]
        self.next_id = 1
        
        self.model_cache = {}  # {model_idx: model}
        self.cache_order = []  # LRU order
        self.max_cache_size = 4
    
    def add_model(self, checkpoint_path, elo=None):
        """Add a new model checkpoint to the pool."""
        self.checkpoint_paths.append(checkpoint_path)
        if elo is not None:
            self.elos.append(elo)
        else:
            self.elos.append(self.elos[0] if self.elos else 1500.0)
        self.model_ids.append(self.next_id)
        model_id = self.next_id
        self.next_id += 1
        return model_id
    
    def _load_model(self, idx):
        """Load model from checkpoint."""
        if idx in self.model_cache:
            self.cache_order.remove(idx)
            self.cache_order.append(idx)
            return self.model_cache[idx]
        
        if len(self.model_cache) >= self.max_cache_size:
            lru_idx = self.cache_order.pop(0)
            del self.model_cache[lru_idx]
        
        model = Policy(self.obs_shape, self.action_space)
        state_dict = torch.load(self.checkpoint_paths[idx], map_location=self.device)
        if isinstance(state_dict, dict) and 'model_state_dict' in state_dict:
            model.base.load_state_dict(state_dict['model_state_dict'])
        else:
            model.base.load_state_dict(state_dict)
        model.to(self.device)
        model.eval()
        
        self.model_cache[idx] = model
        self.cache_order.append(idx)
        return model
    
    def get_model(self, idx):
        """Get model by index, loading from checkpoint if needed."""
        return self._load_model(idx)
    
    def get_random_model(self):
        """Get a random model from the pool."""
        idx = random.randint(0, len(self.checkpoint_paths) - 1)
        return self.get_model(idx), idx
    
    def clear_cache(self):
        """Clear model cache to free memory."""
        self.model_cache.clear()
        self.cache_order.clear()
    
    def get_max_elo(self):
        """Get the maximum ELO score in the pool."""
        return max(self.elos) if self.elos else 0.0
    
    def update_elo(self, model_idx, new_elo):
        """Update ELO score for a model."""
        if 0 <= model_idx < len(self.elos):
            self.elos[model_idx] = new_elo
    
    def get_avg_elo(self):
        """Get average ELO score."""
        return sum(self.elos) / len(self.elos) if self.elos else 0.0


class Evaluator:
    def __init__(self, envs, base_model_pool, device, k_factor=8, initial_elo=1500.0, 
                 num_candidate_baselines=5):
        self.envs = envs
        self.base_model_pool = base_model_pool
        self.device = device
        self.eval_model = None
        self.initial_elo = initial_elo
        self.eval_elo = initial_elo
        self.k_factor = k_factor
        self.num_candidate_baselines = num_candidate_baselines
        
        # Match history: list of dicts with finalized matchup results
        # Each entry: {
        #   'env_idx': int,
        #   'model_rewards': {model_id: avg_reward}  # All model_ids are >= 0 (in pool)
        # }
        self.match_history = []
        
        # Match history buffer: temporary storage for current eval model's results
        # Same format as match_history, but model_id = -1 for eval model
        # Only committed to match_history when eval model is added to pool
        self.match_history_buffer = []
    
    def fit_from_model(self, model, device):
        self.eval_model = model
        self.eval_model.to(device)
        self.eval_model.eval()
        self.eval_elo = self.base_model_pool.get_avg_elo()
    
    def commit_eval_to_pool(self, pool_model_id):
        """
        Commit the eval model's results from buffer to match history.
        Convert model_id from -1 to the actual pool index.
        
        Args:
            pool_model_id: The model ID in the pool where eval model was added
        """
        num_committed = len(self.match_history_buffer)
        
        for match in self.match_history_buffer:
            model_rewards = match['model_rewards'].copy()
            
            # Replace -1 (eval model) with actual pool model_id
            if -1 in model_rewards:
                model_rewards[pool_model_id] = model_rewards.pop(-1)
            
            # Add to match history
            self.match_history.append({
                'env_idx': match['env_idx'],
                'model_rewards': model_rewards
            })
        
        # Clear buffer after committing
        self.match_history_buffer = []
        
        # Recompute ELO with updated history
        self.eval_elo = self._compute_elo_from_history()
        
        print(f"Committed {num_committed} matches to history (eval model -> pool model {pool_model_id})")
    
    def clear_eval_buffer(self):
        """
        Clear the eval buffer without committing to history.
        Called when eval model is not good enough to be added to pool.
        """
        num_cleared = len(self.match_history_buffer)
        self.match_history_buffer = []
        if num_cleared > 0:
            print(f"Cleared {num_cleared} buffered matches (eval model not added to pool)")
    
    def _compute_elo_from_history(self, max_iterations=10, convergence_threshold=0.01, include_buffer=False):
        """
        Recompute ELO scores from scratch using all match history.
        Updates both eval model and baseline models' ELO scores.
        
        Args:
            max_iterations: Maximum number of iterations to run
            convergence_threshold: Stop if max ELO change < threshold
            include_buffer: If True, also include match_history_buffer in computation
                           (for computing eval model's ELO without committing to history)
        """
        # Combine history and optionally buffer
        matches_to_process = self.match_history.copy()
        if include_buffer:
            matches_to_process.extend(self.match_history_buffer)
        
        if not matches_to_process:
            return self.initial_elo
        
        # Initialize ELO scores
        # Eval model: -1
        # Baseline models: 0, 1, 2, ...
        elos = {-1: self.initial_elo}  # Start eval model at initial ELO
        
        # Initialize baseline models with their current pool ELO
        for i in range(len(self.base_model_pool.elos)):
            elos[i] = self.base_model_pool.elos[i]
        
        # Anchor model 0 (SL model) to initial_elo
        elos[0] = self.base_model_pool.initial_elo
        
        # Iteratively update ELO scores until convergence
        for iteration in range(max_iterations):
            old_elos = elos.copy()
            
            # For each match in history, update ELO for all participating models
            for match in matches_to_process:
                model_rewards = match['model_rewards']  # {model_id: avg_reward}
                
                # Get all model pairs from this match
                model_ids = list(model_rewards.keys())
                
                # For each pair of models in this match
                for i, model_id_a in enumerate(model_ids):
                    for model_id_b in model_ids[i+1:]:
                        reward_a = model_rewards[model_id_a]
                        reward_b = model_rewards[model_id_b]
                        
                        # Convert reward difference to match outcome (0 to 1)
                        scale_factor = 1.0
                        score_diff = reward_a - reward_b
                        match_score_a = 1.0 / (1.0 + np.exp(-scale_factor * score_diff))
                        match_score_b = 1.0 - match_score_a
                        
                        # Get current ELO scores
                        elo_a = elos[model_id_a]
                        elo_b = elos[model_id_b]
                        
                        # Calculate expected scores
                        expected_a = 1.0 / (1.0 + 10.0 ** ((elo_b - elo_a) / 400.0))
                        expected_b = 1.0 - expected_a
                        
                        # Update ELO scores
                        # Lock the first baseline model (SL model) to initial_elo
                        if model_id_a != 0:  # Don't update model 0
                            elos[model_id_a] = elo_a + self.k_factor * (match_score_a - expected_a)
                        if model_id_b != 0:  # Don't update model 0
                            elos[model_id_b] = elo_b + self.k_factor * (match_score_b - expected_b)
            
            # Check convergence: max change in any ELO
            max_change = max(abs(elos[k] - old_elos[k]) for k in elos.keys() if k != 0)  # Exclude anchored model
            if max_change < convergence_threshold:
                print(f"ELO computation converged after {iteration + 1} iterations (max_change={max_change:.4f})")
                break
        
        # Update baseline model pool ELOs (except model 0 which is anchored)
        for model_id in range(1, len(self.base_model_pool.elos)):
            if model_id in elos:
                self.base_model_pool.elos[model_id] = elos[model_id]
        
        # Ensure model 0 (SL model) is always anchored to initial_elo
        self.base_model_pool.elos[0] = self.base_model_pool.initial_elo
        
        # Return eval model's ELO
        return elos[-1]
    
    def _run_episodes(self, num_baseline_players, num_episodes):
        """Run episodes and collect results with batched forward passes."""
        num_envs = self.envs.num_envs
        results = []
        obs = self.envs.reset()
        episode_steps = [0] * num_envs
        baseline_model_indices = {}
        
        # Select candidate baseline models
        # Always include: 1) first model (for stability), 2) max ELO model
        total_models = len(self.base_model_pool.checkpoint_paths)
        selected_baseline_models = []
        
        # Add first model (index 0) for stability
        if total_models > 0:
            selected_baseline_models.append(0)
        
        # Add max ELO model (if different from first model)
        max_elo_idx = np.argmax(self.base_model_pool.elos)
        if max_elo_idx not in selected_baseline_models:
            selected_baseline_models.append(max_elo_idx)
        
        # Fill remaining slots with random models
        remaining_slots = self.num_candidate_baselines - len(selected_baseline_models)
        if remaining_slots > 0 and total_models > len(selected_baseline_models):
            available_indices = list(range(total_models))
            # Remove already selected models
            for idx in selected_baseline_models:
                available_indices.remove(idx)
            
            # Sample remaining models
            num_to_sample = min(remaining_slots, len(available_indices))
            if num_to_sample > 0:
                remaining_models = random.sample(available_indices, num_to_sample)
                selected_baseline_models.extend(remaining_models)
        
        for env_idx in range(num_envs):
            baseline_model_indices[env_idx] = [
                random.choice(selected_baseline_models)
                for _ in range(num_baseline_players)
            ]
        env_player_pairs = {}
        for baseline_model_idx in selected_baseline_models:
            env_player_pairs[baseline_model_idx] = []
            for env_idx in range(num_envs):
                for player_idx in range(num_baseline_players):
                    if baseline_model_indices[env_idx][player_idx] == baseline_model_idx:
                        env_player_pairs[baseline_model_idx].append((env_idx, player_idx))

        # Collect all eval model player positions (from num_baseline_players to 3)
        eval_env_player_pairs = [
            (env_idx, player_idx)
            for env_idx in range(num_envs)
            for player_idx in range(num_baseline_players, 4)
        ]
        
        # Track rewards for each model in each environment
        # env_model_stats[env_idx] = {
        #     model_id: {'total_reward': float, 'count': int}
        # }
        # where model_id = -1 for eval model, >= 0 for baseline models
        env_model_stats = {}
        for env_idx in range(num_envs):
            env_model_stats[env_idx] = {}
            
            # Initialize eval model stats (model_id = -1)
            env_model_stats[env_idx][-1] = {'total_reward': 0.0, 'count': 0}
            
            # Initialize baseline model stats
            for player_idx in range(num_baseline_players):
                baseline_model_id = baseline_model_indices[env_idx][player_idx]
                if baseline_model_id not in env_model_stats[env_idx]:
                    env_model_stats[env_idx][baseline_model_id] = {'total_reward': 0.0, 'count': 0}

        # Create progress bar for evaluation
        pbar = tqdm(total=num_episodes, desc=f"Evaluating ({num_baseline_players} baseline players)", unit="episodes")
        
        while len(results) < num_episodes:
            num_envs = obs["observation"].shape[0]
            actions = np.zeros((num_envs, 4), dtype=np.uint8)
            
            obs_tensor = torch.tensor(obs["observation"], dtype=torch.float32).to(self.device)
            mask_tensor = torch.tensor(obs["action_mask"], dtype=torch.float32).to(self.device)
            
            for baseline_model_idx in selected_baseline_models:
                current_env_player_pairs = env_player_pairs[baseline_model_idx]
                
                if current_env_player_pairs:
                    batch_obs = torch.stack([
                        obs_tensor[env_idx, player_idx] 
                        for env_idx, player_idx in current_env_player_pairs
                    ])
                    batch_mask = torch.stack([
                        mask_tensor[env_idx, player_idx]
                        for env_idx, player_idx in current_env_player_pairs
                    ])
                    
                    model = self.base_model_pool.get_model(baseline_model_idx)
                    with torch.no_grad():
                        _, batch_actions, _ = model.act(batch_obs, deterministic=True, action_mask=batch_mask)
                    
                    batch_actions_numpy = batch_actions.cpu().numpy()
                    for i, (env_idx, player_idx) in enumerate(current_env_player_pairs):
                        actions[env_idx, player_idx] = batch_actions_numpy[i]
            
            if eval_env_player_pairs:
                eval_batch_obs = torch.stack([
                    obs_tensor[env_idx, player_idx]
                    for env_idx, player_idx in eval_env_player_pairs
                ])
                eval_batch_mask = torch.stack([
                    mask_tensor[env_idx, player_idx]
                    for env_idx, player_idx in eval_env_player_pairs
                ])
                
                with torch.no_grad():
                    _, eval_batch_actions, _ = self.eval_model.act(
                        eval_batch_obs, deterministic=True, action_mask=eval_batch_mask
                    )
                
                eval_batch_actions_numpy = eval_batch_actions.cpu().numpy()
                for i, (env_idx, player_idx) in enumerate(eval_env_player_pairs):
                    actions[env_idx, player_idx] = eval_batch_actions_numpy[i]
            
            obs, reward, done, _ = self.envs.step(actions)
            
            for env_idx in range(num_envs):
                if done[env_idx]:
                    # Collect rewards for all players
                    all_rewards = reward[env_idx, :]
                    eval_rewards = reward[env_idx, num_baseline_players:]
                    baseline_rewards = reward[env_idx, :num_baseline_players]
                    
                    max_eval_reward = max(eval_rewards)
                    avg_eval_reward = np.mean(eval_rewards)
                    max_baseline_reward = np.max(baseline_rewards)
                    
                    # Update reward statistics by model_id
                    for player_idx in range(4):
                        player_reward = all_rewards[player_idx]
                        
                        # Determine model_id for this player
                        if player_idx < num_baseline_players:
                            # Baseline player
                            model_id = baseline_model_indices[env_idx][player_idx]
                        else:
                            # Eval player
                            model_id = -1
                        
                        # Update stats for this model
                        env_model_stats[env_idx][model_id]['total_reward'] += player_reward
                        env_model_stats[env_idx][model_id]['count'] += 1
                    
                    # Calculate feeding (点炮): check if any eval player has strictly lowest reward
                    feeding = False
                    for eval_idx in range(len(eval_rewards)):
                        eval_player_reward = eval_rewards[eval_idx]
                        is_strictly_lowest = True
                        for other_idx in range(4):
                            if other_idx != (num_baseline_players + eval_idx):
                                if all_rewards[other_idx] <= eval_player_reward:
                                    is_strictly_lowest = False
                                    break
                        if is_strictly_lowest:
                            feeding = True
                            break
                    
                    # Determine win/draw based on max eval reward vs max baseline reward
                    win = max_eval_reward > max_baseline_reward
                    draw = abs(max_eval_reward - max_baseline_reward) < 1e-6
                    
                    results.append({
                        'reward': avg_eval_reward,
                        'max_eval_reward': max_eval_reward,
                        'eval_rewards': eval_rewards,
                        'win': win,
                        'draw': draw,
                        'feeding': feeding,
                        'length': episode_steps[env_idx],
                    })
                    
                    # Update progress bar
                    pbar.update(1)
                    pbar.set_postfix({
                        'draw_rate': f"{sum(r['draw'] for r in results) / len(results):.2%}",
                        'win_rate': f"{sum(r['win'] for r in results) / len(results):.2%}",
                        'avg_reward': f"{np.mean([r['reward'] for r in results]):.2f}",
                    })
                    
                    episode_steps[env_idx] = 0
                else:
                    episode_steps[env_idx] += 1
        
        # Close progress bar
        pbar.close()
        
        # Add matches to buffer (not history yet!)
        # For each environment, record average rewards for each model
        for env_idx in range(num_envs):
            # Calculate average reward for each model in this environment
            model_avg_rewards = {}  # model_id -> avg_reward
            
            for model_id, stats in env_model_stats[env_idx].items():
                if stats['count'] > 0:
                    model_avg_rewards[model_id] = stats['total_reward'] / stats['count']
            
            # Add this environment's match result to buffer (not history!)
            # Only add if we have at least 2 models (eval vs baseline or baseline vs baseline)
            if len(model_avg_rewards) >= 2:
                self.match_history_buffer.append({
                    'env_idx': env_idx,
                    'model_rewards': model_avg_rewards  # {model_id: avg_reward, -1 for eval}
                })
        
        # Recompute ELO from match history (including buffer for eval model's ELO)
        self.eval_elo = self._compute_elo_from_history(include_buffer=True)
        
        self.base_model_pool.clear_cache()
        return results, self.eval_elo
    
    def evaluate(self, num_episodes):
        """Evaluate model against different numbers of baseline players."""
        results = {}
        episodes_per_config = max(1, num_episodes)
        
        initial_elo = self.eval_elo
        
        num_baseline_players = [3]
        for num_baseline in num_baseline_players:
            episode_results, eval_elo = self._run_episodes(num_baseline, episodes_per_config)
            
            if episode_results:
                wins = sum(r['win'] for r in episode_results)
                draws = sum(r['draw'] for r in episode_results)
                feedings = sum(r['feeding'] for r in episode_results)
                total_reward = sum(r['reward'] for r in episode_results)
                total_length = sum(r['length'] for r in episode_results)
                final_elo = eval_elo
                n = len(episode_results)
                
                prefix = f"Eval/{num_baseline}_baseline"
                results[f"{prefix}/win_rate"] = wins / n
                results[f"{prefix}/draw_rate"] = draws / n
                results[f"{prefix}/feeding_rate"] = feedings / n
                results[f"{prefix}/avg_reward"] = total_reward / n
                results[f"{prefix}/avg_length"] = total_length / n
                results[f"{prefix}/elo"] = final_elo
            else:
                prefix = f"Eval/{num_baseline}_baseline"
                results[f"{prefix}/win_rate"] = 0.0
                results[f"{prefix}/draw_rate"] = 0.0
                results[f"{prefix}/feeding_rate"] = 0.0
                results[f"{prefix}/avg_reward"] = 0.0
                results[f"{prefix}/avg_length"] = 0.0
                results[f"{prefix}/elo"] = initial_elo
        
        results['Eval/elo'] = eval_elo
        results['Eval/avg_win_rate'] = np.mean([
            results.get(f'Eval/{i}_baseline/win_rate', 0.0) for i in num_baseline_players
        ])
        results['Eval/avg_feeding_rate'] = np.mean([
            results.get(f'Eval/{i}_baseline/feeding_rate', 0.0) for i in num_baseline_players
        ])
        results['Eval/avg_reward'] = np.mean([
            results.get(f'Eval/{i}_baseline/avg_reward', 0.0) for i in num_baseline_players
        ])
        results['Eval/avg_length'] = np.mean([
            results.get(f'Eval/{i}_baseline/avg_length', 0.0) for i in num_baseline_players
        ])
        
        return results
