'''
注意，botzone 上国标麻将的规则山尾可以吃碰，但是下发库中限制了这种情况，一般不会影响胜负。
所以在采数据的时候按照 botzone 上规则，后面 rl fine-tuning 按照下发库中的规则。
'''
from src.feature import FeatureAgent

import os 
import numpy as np
import torch
import json
import h5py
from datetime import datetime
import shutil
from tqdm import tqdm
import itertools

DATACHUNK_SIZE = 100000


def merge_data(data): 
    return list(itertools.chain.from_iterable(data.values()))

def is_SelfDrawn(scores):
    min_score = min(scores)
    max_score = max(scores)
    return not (max_score == -3 * min_score)

def normalize_reward(scores):
    reward = [-1] * 4
    win_player = scores.index(max(scores))
    lose_player = scores.index(min(scores))
    reward[win_player] = (scores[win_player] / 2) ** 0.5
    if not is_SelfDrawn(scores):
        reward[lose_player] -= 1
    return reward

def parse_match(lines):
    """Parse a single match from text lines"""
    match_data = {
        'id': None, 
        'lines': lines,
        'wind': None,
        'scores': None
    }
    
    for line in lines:
        parts = line.split()
        if line.startswith('Match'):
            match_data['id'] = parts[1]
        elif line.startswith('Wind'):
            match_data['wind'] = int(parts[1])
        elif line.startswith('Score'):
            scores = [int(x) for x in parts[1:]]
            match_data['scores'] = scores
            
    return match_data

def preprocess(match_lines):
    """Process a single match from text format"""
    global data
    
    # Parse match info
    match_data = parse_match(match_lines)
    match_id = match_data['id']
    
    # Filter out matches with low scores or invalid data
    if match_data['scores'] is None or max(match_data['scores']) < 32:
        return
    reward = normalize_reward(match_data['scores'])
    
    # Initialize round wind
    if match_data['wind'] is None:
        return
    
    # Initialize agents with seat wind
    agents = [FeatureAgent(j) for j in range(4)] 
    for agent in agents:
        agent.request2obs(f"Wind {match_data['wind']}")
    
    # Process each line
    i = 0
    match_len = len(match_lines)
    while i < match_len:
        line = match_lines[i].strip()
        parts = line.split()
        
        if "Huang" in parts or "Hu" in parts:
            # for j in range(4): 
            #     obs = agents[j].request2obs(line)
            #     data[j].append({
            #         'observation': obs['observation'],
            #         'action_mask': obs['action_mask'],
            #         'action': 0,
            #         'value': reward[j], 
            #         'done': True, 
            #     })
            break 
        # Skip irrelevant lines (headers, scores, etc.)    
        if not line or any(line.startswith(k) for k in ['Match', 'Wind', 'Fan', 'Score']):
            i += 1
            continue
        assert len(parts) >= 4, f"[Match {match_id}] Invalid line: {line}"
        assert parts[0] == 'Player', f"[Match {match_id}] Invalid line: {line}"
            
        player_id = int(parts[1])
        action_type = parts[2]
        
        # --- Deal (Initial Hand) ---
        if action_type == 'Deal':
            tiles = parts[3:]
            agents[player_id].request2obs('Deal ' + ' '.join(tiles))
        # --- Draw (Player draws a tile) ---
        elif action_type == 'Draw':
            tile = parts[3]
            # Get observation state
            obs = agents[player_id].request2obs(f'Draw {tile}')
            for j in range(4):
                if j != player_id:
                    agents[j].request2obs(f'Player {player_id} Draw')
            
            # Look for the player's immediate decision (Play, AnGang, BuGang, Hu)
            response = None
            if i + 1 < match_len:
                next_line = match_lines[i + 1].strip()
                next_parts = next_line.split()
                # Ensure the next line belongs to the same player
                if len(next_parts) >= 3 and next_parts[0] == 'Player' and int(next_parts[1]) == player_id:
                    act = next_parts[2]
                    # Target is the tile operated on (default to drawn tile)
                    assert len(next_parts) > 3, f"[Match {match_id}] Invalid next line: {next_line} after draw {line}"
                    target = next_parts[3]
                    
                    if act == 'Play': 
                        response = f"Play {target}"
                    elif act in ['AnGang']: 
                        # Gang after drawing is usually treated as AnGang logic here
                        response = f"AnGang {target}"
                    elif act == 'BuGang': 
                        response = f"BuGang {target}"
                    elif act == 'Hu': 
                        response = f"Hu {target}"
                    else:
                        assert False, f"[Match {match_id}] Invalid action type: {act} after draw {line}"
                else:
                    assert False, f"[Match {match_id}] Invalid next line: {next_line} after draw {line}"
            else:
                assert False, f"[Match {match_id}] No next line for draw: {line}"
            
            assert response is not None, f"[Match {match_id}] No response for draw: {line}"
            action = agents[player_id].response2action(response)
            assert obs['action_mask'][action] == 1, f"[Match {match_id}] Invalid action: {response} after draw {line}"
            data[player_id].append({
                'observation': obs['observation'],
                'action_mask': obs['action_mask'],
                'action': action, 
                'value': reward[player_id], 
                'done': False, 
            })
        # --- Play (Player discards a tile - Key Logic) ---
        elif action_type == 'Play':
            tile = parts[3]
            
            # 1. Parse response in the next line (Who Hu/Chi/Peng/Gang/Pass, or who was Ignored)
            responses = {}  # player_id -> response_string
            
            if i + 1 < match_len and not match_lines[i + 1].strip().startswith('Huang'):
                next_line = match_lines[i + 1].strip()
                next_parts = next_line.split()
                
                # Only parse if next line starts with 'Player' (excludes Huang/Score)
                if next_parts[0] != 'Huang' and next_parts[0] != 'Score':
                    assert len(next_parts) >= 4, f"[Match {match_id}] Invalid next line: {next_line} after play {line}"
                responder_id = int(next_parts[1])
                resp_action = next_parts[2]
                
                # Record the actual action taken
                assert resp_action in ['Chi', 'Peng', 'Gang', 'Hu', 'Draw'], f"[Match {match_id}] Invalid action type: {resp_action} after play {line}"
                if resp_action in ['Chi', 'Peng', 'Gang', 'Hu']:
                    # Determine response string format
                    if resp_action == 'Chi':
                        middle_tile = next_parts[3]
                        responses[responder_id] = f"Chi {tile} {middle_tile}"
                    elif resp_action in ['Peng', 'Gang', 'Hu']:
                        assert next_parts[3] == tile, f"[Match {match_id}] Tile {tile} not found in next line: {next_line} after play {line}"
                        responses[responder_id] = f"{resp_action} {tile}"
                    
                    # Parse "Ignore" section to identify players who wanted to act but were ignored
                    j = 4  # Offset after "Player N Action Tile"
                    while j < len(next_parts):
                        assert next_parts[j] == 'Ignore', f"[Match {match_id}] Invalid next line: {next_line} after play {line}"
                        assert j + 4 < len(next_parts) and next_parts[j + 1] == 'Player', f"[Match {match_id}] Invalid next line: {next_line} after play {line}"
                        assert next_parts[j + 1] == 'Player', f"[Match {match_id}] Invalid next line: {next_line} after play {line}"

                        ignored_player = int(next_parts[j + 2])
                        ignored_action = next_parts[j + 3]
                        
                        # Record the action they wanted to take (not Pass!)
                        if ignored_action == 'Chi':
                            middle_tile = next_parts[j + 4]
                            responses[ignored_player] = f"Chi {tile} {middle_tile}"
                        elif ignored_action in ['Peng', 'Gang', 'Hu']:
                            # Peng/Gang/Hu use the played tile
                            responses[ignored_player] = f"{ignored_action} {tile}"
                        else:
                            assert False, f"[Match {match_id}] Invalid action type: {ignored_action} after play {line}"
                        j += 5
            else:
                assert False, f"[Match {match_id}] No next line for play: {line}"
            
            # 2. Update state for all Agents and collect data
            for j in range(4):
                # Update state: someone played 'tile'
                obs = agents[j].request2obs(f'Player {player_id} Play {tile}')
                
                # Only non-playing players need to make decisions
                if j != player_id:
                    action_str = "Pass"
                    if j in responses:
                        action_str = responses[j]

                    action = agents[j].response2action(action_str)
                    assert obs['action_mask'][action] == 1, f"[Match {match_id}] Invalid action: {action} after {action_type} {tile} {line}"
                    data[j].append({
                        'observation': obs['observation'],
                        'action_mask': obs['action_mask'],
                        'action': action, 
                        'value': reward[j], 
                        'done': False, 
                    })
        # --- Chi/Peng/Gang (Action Execution) ---
        elif action_type in ['Chi', 'Peng', 'Gang']:
            assert len(parts) >= 4, f"[Match {match_id}] Invalid line: {line}"
            tile_info = parts[3]
            # Update state for the actor
            obs = {}
            for j in range(4): 
                if action_type == 'Chi':
                    obs[j] = agents[j].request2obs(f'Player {player_id} Chi {tile_info}')
                else:
                    # Peng/Gang don't always need specific tile info here as context is known
                    obs[j] = agents[j].request2obs(f'Player {player_id} {action_type}') 
            
            # Only Chi and Peng are immediately followed by Play
            # Gang (Exposed Kong) is followed by Draw, which is handled by the main loop
            if action_type in ['Chi', 'Peng']:
                if i + 1 < match_len:
                    next_line = match_lines[i + 1].strip()
                    next_parts = next_line.split()
                    assert len(next_parts) >= 4, f"[Match {match_id}] Invalid next line: {next_line} after {action_type} {tile_info} {line}"
                    assert next_parts[0] == 'Player', f"[Match {match_id}] Invalid next line: {next_line} after {action_type} {tile_info} {line}"
                    assert int(next_parts[1]) == player_id, f"[Match {match_id}] Invalid next line: {next_line} after {action_type} {tile_info} {line}"
                    assert next_parts[2] == 'Play', f"[Match {match_id}] Invalid next line: {next_line} after {action_type} {tile_info} {line}"
                    play_tile = next_parts[3]
                    
                    # Get decision for the tile to play after Chi/Peng
                    action = agents[player_id].response2action(f"Play {play_tile}")
                    assert obs[player_id]['action_mask'][action] == 1, f"[Match {match_id}] Invalid action: {action} after {action_type} {tile_info} {line}"
                    data[player_id].append({
                        'observation': obs[player_id]['observation'],
                        'action_mask': obs[player_id]['action_mask'],
                        'action': action, 
                        'value': reward[player_id], 
                        'done': False, 
                    })
        # --- AnGang (Concealed Kong) ---
        elif action_type == 'AnGang':
            # Usually AnGang is a direct response to Draw, handled in the Draw block.
            # This block is mainly for updating the state machine.
            assert len(parts) >= 4, f"[Match {match_id}] Invalid line: {line}"
            tile = parts[3]
            agents[player_id].request2obs(f'Player {player_id} AnGang {tile}')
            for j in range(4): 
                if j != player_id:
                    agents[j].request2obs(f'Player {player_id} AnGang')
        # --- BuGang (Added Kong) ---
        elif action_type == 'BuGang':
            tile = parts[3]
            for j in range(4):
                obs = agents[j].request2obs(f'Player {player_id} BuGang {tile}')
                
                # Check for Robbing the Kong (Hu)
                if j != player_id and i + 1 < match_len:
                    next_line = match_lines[i + 1].strip()
                    next_parts = next_line.split()
                    
                    assert len(next_parts) >= 4, f"[Match {match_id}] Invalid next line: {next_line} after BuGang {tile} {line}"
                    assert next_parts[0] == 'Player', f"[Match {match_id}] Invalid next line: {next_line} after BuGang {tile} {line}"
                    if next_parts[2] == 'Hu' and int(next_parts[1]) == j:
                        action = agents[j].response2action(f"Hu {tile}")
                    else: 
                        action = agents[j].response2action("Pass")
                    assert obs['action_mask'][action] == 1, f"[Match {match_id}] Invalid action: {action} after BuGang {tile} {line}"
                    data[j].append({
                        'observation': obs['observation'],
                        'action_mask': obs['action_mask'],
                        'action': action, 
                        'value': reward[j], 
                        'done': False, 
                    })
                # Note: Implicit Pass for Robbing Kong could be handled here similar to Play,
                # but it's rare and often explicitly Ignored in logs, so skipped for simplicity.
        else:
            assert False, f"[Match {match_id}] Invalid action type: {action_type}"

        i += 1


def load_file(path):
    """Load and process matches from text file"""
    global data, id, total_transitions, dataset_dir
    
    # Extract filename from path for display
    filename = os.path.basename(path)
    
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    
    # Split into matches
    matches = []
    current_match = []
    
    for line in lines:
        line = line.strip()
        if line.startswith('Match'):
            if current_match:
                matches.append(current_match)
            current_match = [line]
        elif line:
            current_match.append(line)
    
    # Add last match
    if current_match:
        matches.append(current_match)
    
    # Process each match with progress bar
    with tqdm(matches, desc=f"Processing {filename}", leave=False) as pbar:
        for match_lines in pbar:
            preprocess(match_lines)
            data_transitions = sum(len(data_) for data_ in data.values())
            pbar.set_postfix(num_transitions=total_transitions+data_transitions)
            if data_transitions > DATACHUNK_SIZE:
                merged_data = merge_data(data)
                with h5py.File(os.path.join(dataset_dir, f'dataset_{id}.h5'), 'w') as f:
                    for key in merged_data[0].keys() : 
                        data_arr = np.stack([np.array(transition[key]) for transition in merged_data])
                        if key == 'value':
                            f.create_dataset(key, data = data_arr.astype(np.float32), dtype='float32')
                        else:
                            f.create_dataset(key, data = data_arr.astype(np.uint8), dtype='uint8')
                    id += 1
                    data = {id: [] for id in range(4)}
                total_transitions += data_transitions


if __name__ == '__main__':
    
    # Create dataset directory with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dataset_dir = f'./supervised/dataset/{timestamp}'
    os.makedirs(dataset_dir, exist_ok=True)
    
    # Copy FeatureAgent source file to dataset directory
    feature_agent_src = './src/feature.py'
    if os.path.exists(feature_agent_src):
        shutil.copy2(feature_agent_src, os.path.join(dataset_dir, 'feature.py'))
        print(f"FeatureAgent source copied to {dataset_dir}/feature.py")
    else:
        print(f"Warning: {feature_agent_src} not found, skipping copy")
    
    data = {id: [] for id in range(4)}
    data_path = './supervised/data/ijcai_dataset/raw/'
    id = 0
    total_transitions = 0
    for root, dirs, files in os.walk(data_path):
        for file in files:
            file_path = os.path.join(root, file)
            if os.path.isfile(file_path) : 
                load_file(file_path)
                
    merged_data = merge_data(data)
    # Save remaining data
    if len(merged_data) > 0:
        with h5py.File(os.path.join(dataset_dir, f'dataset_{id}.h5'), 'w') as f:
            for key in merged_data[0].keys() : 
                data_arr = np.stack([np.array(transition[key]) for transition in merged_data])
                if key == 'value':
                    f.create_dataset(key, data = data_arr.astype(np.float32), dtype='float32')
                else:
                    f.create_dataset(key, data = data_arr.astype(np.uint8), dtype='uint8')
        print(f"Final dataset saved: {len(merged_data)} transitions")
    
    print(f"\nDataset saved to {dataset_dir}")
    print(f"Total number of dataset files: {id + 1}")

