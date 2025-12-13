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
import random
import multiprocessing

DATACHUNK_SIZE = 100000


def merge_data(data): 
    # data is dict {0:[], 1:[], ...}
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
        'scores': None,
        'fans': []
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
        elif line.startswith('Fan'):
            match_data['fans'].append(line)
            
    return match_data

def get_all_mappings(match_fans):
    """
    Generate ALL valid tile mapping dictionaries based on fans and user rules.
    Returns a list of mapping dictionaries.
    """
    
    has_reversible = any("推不倒" in f for f in match_fans)
    has_all_green = any("绿一色" in f for f in match_fans)
    
    mappings = []
    
    # Base Components
    base_suits = ['W', 'B', 'T']
    base_dragons = ['J1', 'J2', 'J3']
    
    # 1. Suits Permutations
    if has_reversible:
        # Reversible: Identity only
        suit_perms = [tuple(base_suits)]
    elif has_all_green:
        # All Green: Swap B/W, Keep T
        # (W, B, T) -> (W, B, T) and (B, W, T)
        # T is always index 2.
        suit_perms = [('W', 'B', 'T'), ('B', 'W', 'T')]
    else:
        # Normal: All 6 permutations
        suit_perms = list(itertools.permutations(base_suits))
        
    # 2. Dragons Permutations
    if has_reversible:
        # Reversible: Swap J1/J2. J3 fixed.
        # (J1, J2, J3) -> (J1, J2, J3) and (J2, J1, J3)
        dragon_perms = [('J1', 'J2', 'J3'), ('J2', 'J1', 'J3')]
    elif has_all_green:
        # All Green: Swap J1/J3. J2 fixed.
        # (J1, J2, J3) -> (J1, J2, J3) and (J3, J2, J1)
        dragon_perms = [('J1', 'J2', 'J3'), ('J3', 'J2', 'J1')]
    else:
        # Normal: All 6 permutations
        dragon_perms = list(itertools.permutations(base_dragons))
        
    # 3. Numbers Permutations (Identity vs Symmetric Swap)
    if has_reversible or has_all_green:
        # Identity only
        number_ops = [False]
    else:
        # Normal: Identity (False) and Swap (True)
        number_ops = [False, True]
        
    # Generate Cartesian Product
    for s_perm in suit_perms:
        for d_perm in dragon_perms:
            for swap_nums in number_ops:
                
                # Build the map
                full_map = {}
                
                # Suits Map
                suit_map = {old: new for old, new in zip(base_suits, s_perm)}
                
                # Dragons Map
                dragon_map = {old: new for old, new in zip(base_dragons, d_perm)}
                
                # Number Map
                if swap_nums:
                    number_map = {i: 10 - i for i in range(1, 10)}
                else:
                    number_map = {i: i for i in range(1, 10)}
                    
                # Build full tile map string -> string
                
                # Map suited tiles
                for suit_char in base_suits:
                    for num in range(1, 10):
                        old_tile = f"{suit_char}{num}"
                        
                        new_suit = suit_map[suit_char]
                        new_num = number_map[num]
                        new_tile = f"{new_suit}{new_num}"
                        
                        full_map[old_tile] = new_tile
                        
                # Map dragons
                for d in base_dragons:
                    full_map[d] = dragon_map[d]
                    
                # Map winds (F1-F4) - identity
                for i in range(1, 5):
                    w = f"F{i}"
                    full_map[w] = w
                    
                mappings.append(full_map)
                
    return mappings

def apply_mapping(line, tile_map):
    """Apply tile mapping to a line string"""
    parts = line.split()
    new_parts = []
    
    for part in parts:
        # Check if part is a valid tile
        if part in tile_map:
            new_parts.append(tile_map[part])
        else:
            new_parts.append(part)
            
    return " ".join(new_parts)

def process_match_logic_worker(match_lines, tile_map=None):
    """
    Worker version of process_match_logic.
    Returns a list of transitions instead of modifying global data.
    """
    local_data = {j: [] for j in range(4)}
    
    match_data = parse_match(match_lines)
    match_id = match_data['id']
    
    # Filter out matches with low scores or invalid data
    if match_data['scores'] is None or max(match_data['scores']) < 32:
        return []
    reward = normalize_reward(match_data['scores'])
    
    # Initialize round wind
    if match_data['wind'] is None:
        return []
    
    # Initialize agents with seat wind
    agents = [FeatureAgent(j) for j in range(4)] 
    for agent in agents:
        agent.request2obs(f"Wind {match_data['wind']}")
    
    # Process each line
    i = 0
    match_len = len(match_lines)
    while i < match_len:
        line = match_lines[i].strip()
        
        # Apply mapping if needed
        if tile_map:
            line = apply_mapping(line, tile_map)
            
        parts = line.split()
        
        if "Huang" in parts or "Hu" in parts:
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
                if tile_map: next_line = apply_mapping(next_line, tile_map)
                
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
            local_data[player_id].append({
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
                if tile_map: next_line = apply_mapping(next_line, tile_map)
                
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
                    local_data[j].append({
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
                    if tile_map: next_line = apply_mapping(next_line, tile_map)
                    
                    next_parts = next_line.split()
                    assert len(next_parts) >= 4, f"[Match {match_id}] Invalid next line: {next_line} after {action_type} {tile_info} {line}"
                    assert next_parts[0] == 'Player', f"[Match {match_id}] Invalid next line: {next_line} after {action_type} {tile_info} {line}"
                    assert int(next_parts[1]) == player_id, f"[Match {match_id}] Invalid next line: {next_line} after {action_type} {tile_info} {line}"
                    assert next_parts[2] == 'Play', f"[Match {match_id}] Invalid next line: {next_line} after {action_type} {tile_info} {line}"
                    play_tile = next_parts[3]
                    
                    # Get decision for the tile to play after Chi/Peng
                    action = agents[player_id].response2action(f"Play {play_tile}")
                    assert obs[player_id]['action_mask'][action] == 1, f"[Match {match_id}] Invalid action: {action} after {action_type} {tile_info} {line}"
                    local_data[player_id].append({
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
                    if tile_map: next_line = apply_mapping(next_line, tile_map)
                    
                    next_parts = next_line.split()
                    
                    assert len(next_parts) >= 4, f"[Match {match_id}] Invalid next line: {next_line} after BuGang {tile} {line}"
                    assert next_parts[0] == 'Player', f"[Match {match_id}] Invalid next line: {next_line} after BuGang {tile} {line}"
                    if next_parts[2] == 'Hu' and int(next_parts[1]) == j:
                        action = agents[j].response2action(f"Hu {tile}")
                    else: 
                        action = agents[j].response2action("Pass")
                    assert obs['action_mask'][action] == 1, f"[Match {match_id}] Invalid action: {action} after BuGang {tile} {line}"
                    local_data[j].append({
                        'observation': obs['observation'],
                        'action_mask': obs['action_mask'],
                        'action': action, 
                        'value': reward[j], 
                        'done': False, 
                    })
        else:
            assert False, f"[Match {match_id}] Invalid action type: {action_type}"

        i += 1
        
    # Flatten local data for this match
    return merge_data(local_data)

def process_single_match(match_lines):
    """
    Process a single match (and all augmented versions).
    Executed in a worker process.
    """
    try:
        # Parse match initially to check fans
        match_data = parse_match(match_lines)
        
        # Get all 72 mappings (or fewer for special fans)
        all_mappings = get_all_mappings(match_data['fans'])
        
        all_transitions = []
        # Process each mapping
        for tile_map in all_mappings:
            transitions = process_match_logic_worker(match_lines, tile_map=tile_map)
            all_transitions.extend(transitions)
            
        return all_transitions
    except Exception as e:
        # Catch exceptions to prevent crashing the pool
        print(f"Error processing match: {e}")
        return []

def get_matches_from_file(path):
    """Load matches from text file into a list"""
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    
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
    
    if current_match:
        matches.append(current_match)
        
    return matches

def save_chunk(transitions, dataset_dir, file_id):
    """Save a chunk of transitions to h5"""
    if not transitions:
        return
        
    filepath = os.path.join(dataset_dir, f'dataset_{file_id}.h5')
    with h5py.File(filepath, 'w') as f:
        for key in transitions[0].keys(): 
            data_arr = np.stack([np.array(t[key]) for t in transitions])
            if key == 'value':
                f.create_dataset(key, data = data_arr.astype(np.float32), dtype='float32')
            else:
                f.create_dataset(key, data = data_arr.astype(np.uint8), dtype='uint8')
    # print(f"Saved chunk {file_id} with {len(transitions)} transitions")

if __name__ == '__main__':
    # Set start method to spawn to ensure clean environment for workers (optional but good for some libs)
    # multiprocessing.set_start_method('spawn') 
    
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
    
    data_path = './supervised/data/ijcai_dataset/raw/'
    
    # 1. Collect all matches first
    print("Collecting matches from files...")
    all_matches = []
    for root, dirs, files in os.walk(data_path):
        for file in files:
            file_path = os.path.join(root, file)
            if os.path.isfile(file_path): 
                matches = get_matches_from_file(file_path)
                all_matches.extend(matches)
    
    print(f"Total matches found: {len(all_matches)}")
    
    # 2. Process in parallel
    num_processes = max(1, multiprocessing.cpu_count() - 2) # Leave some cores for system
    print(f"Starting processing with {num_processes} processes...")
    
    id = 0
    total_transitions = 0
    buffer = []
    
    with multiprocessing.Pool(processes=num_processes) as pool:
        # Use imap_unordered for better performance as order doesn't matter
        # Chunksize > 1 reduces IPC overhead
        iterator = pool.imap_unordered(process_single_match, all_matches, chunksize=4)
        
        with tqdm(total=len(all_matches), desc="Processing Matches") as pbar:
            for match_transitions in iterator:
                buffer.extend(match_transitions)
                
                if len(buffer) >= DATACHUNK_SIZE:
                    # Extract chunk
                    chunk = buffer[:DATACHUNK_SIZE]
                    buffer = buffer[DATACHUNK_SIZE:]
                    
                    # Save chunk
                    save_chunk(chunk, dataset_dir, id)
                    
                    total_transitions += len(chunk)
                    id += 1
                
                pbar.update(1)
                pbar.set_postfix(saved_transitions=total_transitions, buffer_size=len(buffer))
    
    # Save remaining buffer
    if buffer:
        save_chunk(buffer, dataset_dir, id)
        total_transitions += len(buffer)
        id += 1
        
    print(f"\nDataset saved to {dataset_dir}")
    print(f"Total files: {id}")
    print(f"Total transitions: {total_transitions}")
