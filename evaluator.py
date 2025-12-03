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
        self.elos = [initial_elo]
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
    def __init__(self, envs, base_model_pool, device, k_factor=32, initial_elo=1500.0, 
                 elo_update_interval=10, num_candidate_baselines=20):
        self.envs = envs
        self.base_model_pool = base_model_pool
        self.device = device
        self.eval_model = None
        self.initial_elo = initial_elo
        self.eval_elo = initial_elo
        self.k_factor = k_factor
        self.elo_update_interval = elo_update_interval
        self.num_candidate_baselines = num_candidate_baselines
    
    def fit_from_model(self, model, device):
        self.eval_model = model
        self.eval_model.eval()
        self.eval_elo = self.base_model_pool.get_avg_elo()
    
    def _update_elo(self, elo_a, elo_b, score_a):
        """Update ELO scores after a match."""
        expected_a = 1.0 / (1.0 + 10.0 ** ((elo_b - elo_a) / 400.0))
        new_elo_a = elo_a + self.k_factor * (score_a - expected_a)
        new_elo_b = elo_b + self.k_factor * ((1.0 - score_a) - (1.0 - expected_a))
        return new_elo_a, new_elo_b
    
    def _run_episodes(self, num_baseline_players, num_episodes):
        """Run episodes and collect results with batched forward passes."""
        num_envs = self.envs.num_envs
        results = []
        obs = self.envs.reset()
        episode_steps = [0] * num_envs
        baseline_model_indices = {}
        
        # For accumulating ELO updates
        accumulated_elo_updates = []
        episodes_since_last_update = 0
        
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
                    # Collect rewards for all eval policies (from num_baseline_players to 3)
                    eval_rewards = reward[env_idx, num_baseline_players:]
                    max_eval_reward = max(eval_rewards)
                    avg_eval_reward = np.mean(eval_rewards)
                    
                    # Collect rewards for all baseline policies
                    baseline_rewards = reward[env_idx, :num_baseline_players]
                    max_baseline_reward = np.max(baseline_rewards)
                    
                    # Get all player rewards for feeding rate calculation
                    all_rewards = reward[env_idx, :]
                    
                    # Calculate feeding (点炮): check if any eval player has strictly lowest reward
                    # A player is "feeding" if their reward is strictly less than all other players
                    feeding = False
                    for eval_idx in range(len(eval_rewards)):
                        eval_player_reward = eval_rewards[eval_idx]
                        # Check if this eval player has strictly lowest reward among all players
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
                    draw = abs(max_eval_reward - max_baseline_reward) < 1e-6 and max_eval_reward > 0
                    
                    # Calculate ELO updates for each eval-baseline pair
                    # Scale factor for sigmoid: adjust based on typical reward ranges
                    scale_factor = 0.2
                    
                    if num_baseline_players > 0:
                        # For each eval policy, calculate ELO against each baseline policy
                        for eval_idx in range(len(eval_rewards)):
                            eval_reward = eval_rewards[eval_idx]
                            
                            for baseline_idx in range(num_baseline_players):
                                baseline_reward = baseline_rewards[baseline_idx]
                                # print(f"env_idx: {env_idx}, baseline_idx: {baseline_idx}")
                                # print(f"baseline_model_indices[env_idx][baseline_idx]: {baseline_model_indices[env_idx][baseline_idx]}")
                                baseline_elo = self.base_model_pool.elos[baseline_model_indices[env_idx][baseline_idx]]
                                
                                # Calculate score based on reward difference
                                score = eval_reward - baseline_reward
                                score = 1.0 / (1.0 + np.exp(-scale_factor * score))
                                
                                # Update ELO for this pair and accumulate
                                new_elo, _ = self._update_elo(self.eval_elo, baseline_elo, score)
                                accumulated_elo_updates.append(new_elo)
                    
                    episodes_since_last_update += 1
                    
                    # Update ELO every elo_update_interval episodes
                    if episodes_since_last_update >= self.elo_update_interval:
                        if accumulated_elo_updates:
                            # Average all accumulated ELO updates
                            new_eval_elo = np.mean(accumulated_elo_updates)
                            self.eval_elo = new_eval_elo
                            accumulated_elo_updates = []
                        episodes_since_last_update = 0
                    
                    results.append({
                        'reward': avg_eval_reward,
                        'max_eval_reward': max_eval_reward,  # The best eval player's reward
                        'eval_rewards': eval_rewards,  # Keep individual rewards for analysis
                        'win': win,
                        'draw': draw,
                        'feeding': feeding,  # Whether any eval player has strictly lowest reward
                        'length': episode_steps[env_idx],
                        'elo': self.eval_elo  # Current ELO (updated every interval)
                    })
                    
                    # Update progress bar
                    pbar.update(1)
                    pbar.set_postfix({
                        'win_rate': f"{sum(r['win'] for r in results) / len(results):.2%}",
                        'avg_reward': f"{np.mean([r['reward'] for r in results]):.2f}",
                        'elo': f"{self.eval_elo:.0f}"
                    })
                    
                    episode_steps[env_idx] = 0
                else:
                    episode_steps[env_idx] += 1
        
        # Close progress bar
        pbar.close()
        
        # Update ELO with any remaining accumulated updates
        if accumulated_elo_updates:
            new_eval_elo = np.mean(accumulated_elo_updates)
            self.eval_elo = new_eval_elo
            
        self.base_model_pool.clear_cache()
        return results
    
    def evaluate(self, num_episodes):
        """Evaluate model against different numbers of baseline players."""
        results = {}
        episodes_per_config = max(1, num_episodes)
        
        initial_elo = self.eval_elo
        
        num_baseline_players = [3]
        for num_baseline in num_baseline_players:
            episode_results = self._run_episodes(num_baseline, episodes_per_config)
            
            if episode_results:
                wins = sum(r['win'] for r in episode_results)
                draws = sum(r['draw'] for r in episode_results)
                feedings = sum(r['feeding'] for r in episode_results)
                total_reward = sum(r['reward'] for r in episode_results)
                total_length = sum(r['length'] for r in episode_results)
                final_elo = self.eval_elo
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
        
        results['Eval/elo'] = self.eval_elo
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
