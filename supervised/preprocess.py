'''
注意，botzone 上国标麻将的规则山尾可以吃碰，但是下发库中限制了这种情况，一般不会影响胜负。
所以在采数据的时候按照 botzone 上规则，后面 rl fine-tuning 按照下发库中的规则。
'''
from a2c_ppo_acktr.feature import FeatureAgent


import os 
import numpy as np
import torch
import json
import h5py

def formatter (response) : 
    myresponse = response.copy()
    for i, s in enumerate(response) : 
        myresponse[i] = s.capitalize()
        if s == 'BUGANG' or s == 'ANGANG' : 
            myresponse[i] = myresponse[i][:2] + myresponse[i][2].upper() + myresponse[i][3:]
    return myresponse

def preprocess (trajectory) : 
    if np.array(trajectory['scores']).max() < 32 : 
        return 
    agents = [FeatureAgent(0)] * 4
    angang = [-1] * 4
    angangtile = None
    ### 注意修改 botzone respone 为全大写，本地有大小写区分的情况。
    for i in range(len(trajectory['log']) // 2) : 
        for j in range(4) : 
            # print(i, j)
            request = trajectory['log'][2 * i]['output']['content'][str(j)] 
            response = trajectory['log'][2 * i + 1][str(j)]['response']
            request = request.split()
            response = formatter(response.split())
            # if j == 0 : 
                # print(i, j)
                # print(request)
                # print(response)
                # print(agents[j].packs[0])
                # print(agents[j].hand)
            '''
            if j == 1 and len(agents[j].packs[0]) * 3 + len(agents[j].hand) > 13: 
                print(i, len(agents[j].packs[0]) * 3 + len(agents[j].hand))
            '''
            if request[0] == '0' : 
                seatWind = int(request[1])
                agents[j] = FeatureAgent(seatWind)
                agents[j].request2obs('Wind %s' % request[2])
            elif request[0] == '1' : 
                agents[j].request2obs(' '.join(['Deal', *request[5:]]))
            elif request[0] == '2' : 
                obs = agents[j].request2obs('Draw %s' % request[1])
                if response[0] == 'Gang':
                    response[0] = 'AnGang'
                    angang[j] = i
                    angangtile = response[1]
                response = ' '.join(response)
                action = agents[j].response2action(response)
                if obs['action_mask'][action] != 1 : 
                    continue
                assert obs['action_mask'][action]
                data.append({
                    'observation' : obs['observation'], 
                    'action_mask' : obs['action_mask'], 
                    'action' : action
                })
            else : 
                p = int(request[1])
                if request[2] == 'DRAW':
                    agents[j].request2obs('Player %d Draw' % p)
                elif request[2] == 'GANG':
                    if angang[p] == i - 1 and p == j :
                        agents[j].request2obs('Player %d AnGang %s' % (p, angangtile))
                    elif angang[p] == i - 1 :
                        agents[j].request2obs('Player %d AnGang' % p)
                    else:
                        agents[j].request2obs('Player %d Gang' % p)
                elif request[2] == 'BUGANG':
                    obs = agents[j].request2obs('Player %d BuGang %s' % (p, request[3]))
                    if p != j :
                        response = ' '.join(response)
                        action = agents[j].response2action(response)
                        if obs['action_mask'][action] != 1 : 
                            continue
                        assert obs['action_mask'][action]
                        data.append({
                            'observation' : obs['observation'], 
                            'action_mask' : obs['action_mask'], 
                            'action' : action
                        })
                else:
                    if request[2] == 'CHI':
                        agents[j].request2obs('Player %d Chi %s' % (p, request[3]))
                    elif request[2] == 'PENG':
                        agents[j].request2obs('Player %d Peng' % p)
                    obs = agents[j].request2obs('Player %d Play %s' % (p, request[-1]))
                    if p == j:
                        continue
                    else:
                        myresponse = ' '.join(response)
                        if response[0] == 'Hu' or response == 'Pass':
                            action = agents[j].response2action(myresponse)
                            if obs['action_mask'][action] != 1 : 
                                continue
                            assert obs['action_mask'][action]
                            data.append({
                                'observation' : obs['observation'], 
                                'action_mask' : obs['action_mask'], 
                                'action' : action
                            })
                        elif response[0] == 'Gang':
                            myresponse += ' ' + request[-1]
                            action = agents[j].response2action(myresponse)
                            if obs['action_mask'][action] != 1 : 
                                continue
                            assert obs['action_mask'][action]
                            data.append({
                                'observation' : obs['observation'], 
                                'action_mask' : obs['action_mask'], 
                                'action' : action
                            })
                        elif response[0] in ('Peng', 'Chi') :
                            if response[0] == 'Peng' : 
                                action = agents[j].response2action(response[0] + ' ' + request[-1])
                                '''
                                if obs['action_mask'][action] != 1 : 
                                    # print(action, agents[j].action2response(action))
                                    # print(agents[j].hand)
                                    for k in range(len(obs['action_mask'])) : 
                                        if obs['action_mask'][k] == 1 : 
                                            print(k, agents[j].action2response(k))
                                '''
                                if obs['action_mask'][action] != 1 : 
                                    continue
                                assert obs['action_mask'][action]
                                data.append({
                                    'observation' : obs['observation'], 
                                    'action_mask' : obs['action_mask'], 
                                    'action' : action
                                })                            
                            else : 
                                assert(request[-1][0] == response[1][0])
                                action = agents[j].response2action(response[0] + ' ' + request[-1] + ' ' + response[1])
                                
                                '''
                                if obs['action_mask'][action] != 1 : 
                                    print(action, agents[j].action2response(action))
                                    print(agents[j].hand)
                                    for k in range(len(obs['action_mask'])) : 
                                        if obs['action_mask'][k] == 1 : 
                                            print(k, agents[j].action2response(k))
                                '''
                                if obs['action_mask'][action] != 1 : 
                                    continue 
                                data.append({
                                    'observation' : obs['observation'], 
                                    'action_mask' : obs['action_mask'], 
                                    'action' : action
                                })     
                                obs = agents[j].request2obs('Player %d '% j + ' '.join(response))
                                action = agents[j].response2action("Play " + response[2])
                                if obs['action_mask'][action] == 1 : 
                                    data.append({
                                        'observation' : obs['observation'], 
                                        'action_mask' : obs['action_mask'], 
                                        'action' : action
                                    })    
                                agents[j].request2obs('Player %d Un' % j + ' '.join(response))



                

def load_file (path) : 
    try : 
        with open(path, "r", encoding = "utf-8") as f :
            for i, line in enumerate(f) :
                if line.strip() :
                    # print(f"cur file : {path}, cur line : {i}")
                    try:
                        trajectory = json.loads(line)
                        preprocess(trajectory)
                    except json.JSONDecodeError as e:
                        print(f"file : {path} [Line {i+1}] JSONDecodeError: {e}")
                        continue
    except UnicodeDecodeError: 
        return 


if __name__ == '__main__':
    
    data = []
    data_path = './supervised/data/'
    id = 0
    for root, dirs, files in os.walk(data_path):
        for file in files:
            file_path = os.path.join(root, file)
            if os.path.isfile(file_path) : 
                load_file(file_path)
                num = len(data)
                print(f"finish {file_path}, transitions num = {num}")
                if num > 100000 : 
                    with h5py.File(os.path.join('./supervised/dataset', f'dataset_{id}.h5'), 'w') as f:
                        for key in data[0].keys() : 
                            data_arr = np.stack([np.array(transition[key]) for transition in data])
                            f.create_dataset(key, data = data_arr.astype(np.int16), dtype='int16')
                    id += 1
                    data = []
                

    os.makedirs("./supervised/dataset", exist_ok=True)
    with h5py.File(os.path.join('./supervised/dataset', f'dataset_{id}.h5'), 'w') as f:
        for key in data[0].keys() : 
            data_arr = np.stack([np.array(transition[key]) for transition in data])
            f.create_dataset(key, data = data_arr.astype(np.int16), dtype='int16')
