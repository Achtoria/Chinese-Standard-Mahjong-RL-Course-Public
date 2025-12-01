import gymnasium as gym
from gymnasium.spaces import Dict, Discrete, Box
from src.agent import MahjongGBAgent
from src.feature import FeatureAgent
import numpy as np
from collections import OrderedDict

import random
from collections import defaultdict

try:
    from MahjongGB import MahjongFanCalculator, MahjongShanten
except:
    print('MahjongGB library required! Please visit https://github.com/ailab-pku/PyMahjongGB for more information.')
    raise

class Error(Exception):
    """Custom exception for MahjongGB environment errors with detailed context"""
    def __init__(self, message):
        self.message = message
        super().__init__(self.message)

class MahjongGBEnv(gym.Env):
    
    agent_names = ['player_%d' % i for i in range(1, 5)]
    
    def __init__(self):
        self.agentclz = FeatureAgent
        assert issubclass(self.agentclz, MahjongGBAgent), "ageng_clz must be a subclass of MahjongGBAgent!"
        self.duplicate = True
        # Init random seed
        self.variety = -1
        self.observation_space = Dict({
            'observation': Box(0, 1, (4, self.agentclz.OBS_SIZE, 4, 9), dtype=np.uint8), 
            'action_mask': Box(0, 1, (4, self.agentclz.ACT_SIZE,), dtype=np.uint8)
        })
        self.observation_space.spaces = OrderedDict(sorted(self.observation_space.spaces.items()))
        self.action_space = self.agentclz.action_space
        self.default_action_mask = np.zeros(self.agentclz.ACT_SIZE, dtype=np.uint8)
        self.default_action_mask[-1] = 1
    
    def seed(self, seed = None):
        if seed is not None:
            assert seed >= 0, "seed must be a non-negative integer!"
            random.seed(seed)
        self.variety = -1 if seed is None else seed

    def reset(self, seed = None, options = None):
        super().reset(seed = seed)

        opponent_mask = 0.0
        prevalentWind = -1
        tileWall = ''
        # Create agents to process features
        self.opponent_mask = opponent_mask
        self.agents = [self.agentclz(i) for i in range(4)]
        self.reward = None
        self.done = False
        # Init random seed
        if self.variety > 0: 
            self.variety = random.randint(0, self.variety)
            random.seed(self.variety)
        # Init prevalent wind
        self.prevalentWind = random.randint(0, 3) if prevalentWind < 0 else prevalentWind
        for agent in self.agents:
            agent.request2obs('Wind %d' % self.prevalentWind)
        # Prepare tile wall
        if tileWall:
            self.tileWall = tileWall.split()
        else:
            self.tileWall = []
            for j in range(4):
                for i in range(1, 10):
                    self.tileWall.append('W' + str(i))
                    self.tileWall.append('B' + str(i))
                    self.tileWall.append('T' + str(i))
                for i in range(1, 5):
                    self.tileWall.append('F' + str(i))
                for i in range(1, 4):
                    self.tileWall.append('J' + str(i))
            random.shuffle(self.tileWall)
        self.originalTileWall = ' '.join(self.tileWall)
        if self.duplicate:
            self.tileWall = [self.tileWall[i * 34 : (i + 1) * 34] for i in range(4)]
        self.shownTiles = defaultdict(int)
        # Deal cards
        self._deal()
        return self._obs(), self._info()
    
    def bestshanten (self, pack, hand) : 
        try : 
            shanten = MahjongShanten(tuple(pack), tuple(hand))
        except TypeError as e : 
            shanten = 114514 
            for tile in hand : 
                hand_copy = hand.copy()
                hand_copy.remove(tile)
                shanten = min(shanten, MahjongShanten(tuple(pack), tuple(hand_copy)))
        return shanten

    def step(self, action_np):
        self.reward = [0] * 4
        # shanten_before = [self.bestshanten(self.packs[i], self.hands[i]) for i in range(4)]
        try:
            if self.state == 0:
                # After Chi/Peng, prepare to Play
                response = self.agents[self.curPlayer].action2response(action_np[self.curPlayer]).split()
                if response[0] == 'Play':
                    self._discard(self.curPlayer, response[1])
                else:
                    raise Error(f"State 0 (After Chi/Peng): Player {self.curPlayer} invalid action '{response[0]}', expected 'Play'")
                self.isAboutKong = False
            elif self.state == 1:
                # After Draw, prepare to Hu/Play/AnGang/BuGang
                response = self.agents[self.curPlayer].action2response(action_np[self.curPlayer]).split()
                if response[0] == 'Hu':
                    self._checkMahjong(self.curPlayer, isSelfDrawn = True, isAboutKong = self.isAboutKong)
                elif response[0] == 'Play':
                    self.hands[self.curPlayer].append(self.curTile)
                    self._discard(self.curPlayer, response[1])
                elif response[0] == 'AnGang' and not self.myWallLast and not self.wallLast:
                    self._concealedKong(self.curPlayer, response[1])
                elif response[0] == 'BuGang' and not self.myWallLast and not self.wallLast:
                    self._promoteKong(self.curPlayer, response[1])
                else:
                    raise Error(f"State 1 (After Draw): Player {self.curPlayer} invalid action '{response[0]}' or wall constraint violated (myWallLast={self.myWallLast}, wallLast={self.wallLast})")
            elif self.state == 2:
                # After Play, prepare to Chi/Peng/Gang/Hu/Pass
                responses = {i : self.agents[i].action2response(action_np[i]) for i in range(4) if i != self.curPlayer}
                t = {i : responses[i].split() for i in responses}
                # Priority: Hu > Peng/Gang > Chi
                for j in range(1, 4):
                    i = (self.curPlayer + j) % 4
                    if t[i][0] == 'Hu':
                        self._checkMahjong(i)
                        break
                else:
                    for j in range(1, 4):
                        i = (self.curPlayer + j) % 4
                        if t[i][0] == 'Gang' and self._canDrawTile(i) and not self.wallLast:
                            self._kong(i, self.curTile)
                            break
                        elif t[i][0] == 'Peng' and not self.wallLast:
                            self._pung(i, self.curTile)
                            break
                    else:
                        i = (self.curPlayer + 1) % 4
                        if t[i][0] == 'Chi' and not self.wallLast:
                            self._chow(i, t[i][1])
                        else:
                            for j in range(1, 4):
                                i = (self.curPlayer + j) % 4
                                if t[i][0] != 'Pass': raise Error(f"State 2 (After Play): Player {i} invalid action '{t[i][0]}', expected 'Pass' when no one claims")
                            if self.wallLast:
                                # A draw
                                self.obs = {i : self.agents[i].request2obs('Huang') for i in range(4)}
                                self.reward = [0, 0, 0, 0]
                                self.done = True
                            else:
                                # Next player
                                self.curPlayer = (self.curPlayer + 1) % 4
                                self._draw(self.curPlayer)
            elif self.state == 3:
                # After BuGang, prepare to Hu/Pass
                responses = {i : self.agents[i].action2response(action_np[i]) for i in range(4) if i != self.curPlayer}
                for j in range(1, 4):
                    i = (self.curPlayer + j) % 4
                    if responses[i] == 'Hu':
                        self._checkMahjong(i, isAboutKong = True)
                        break
                else:
                    for j in range(1, 4):
                        i = (self.curPlayer + j) % 4
                        if responses[i] != 'Pass': raise Error(f"State 3 (After BuGang): Player {i} invalid action '{responses[i]}', expected 'Pass' or 'Hu'")
                    self._draw(self.curPlayer)
        except Error as e:
            print(f"Error: {e.message}")
            # Try to extract player ID from error message or default to curPlayer
            try:
                # Extract player number from error message if present
                import re
                match = re.search(r'Player (\d+)', e.message)
                player = int(match.group(1)) if match else self.curPlayer
            except:
                player = self.curPlayer
            self.obs = {i : self.agents[i].request2obs('Player %d Invalid' % player) for i in range(4)}
            self.reward = [10] * 4
            self.reward[player] = -30
            self.done = True
        shanten_after = [self.bestshanten(self.packs[i], self.hands[i]) for i in range(4)]
        '''
        for i in range(4) : 
            if shanten_before[i] > shanten_after[i] : 
                self.reward[i] += 0.1 * (shanten_before[i] - shanten_after[i])
            else : 
                self.reward[i] += 1.0 * (shanten_before[i] - shanten_after[i])
        '''
        return self._obs(), self._reward(), self._done(), False, self._info()
        
    def _obs(self): 
        obs = {
            "observation" : np.zeros((4, self.agentclz.OBS_SIZE, 4, 9), dtype=np.uint8), 
            "action_mask" : np.zeros((4, self.agentclz.ACT_SIZE), dtype=np.uint8)
        }
        # print(self.obs.keys())
        for k in range(4) : 
            if k in self.obs.keys() : 
                obs["observation"][k] = self.obs[k]["observation"]
                obs["action_mask"][k] = self.obs[k]["action_mask"]
            else : 
                obs["observation"][k] = self.agents[k]._obs()["observation"]
                # Set the agent can not action in this environment
                obs["observation"][k][self.agentclz.OFFSET_OBS['CAN_ACTION']] = 0
                obs["action_mask"][k] = self.default_action_mask
        return obs
    
    def _reward(self):
        return np.array([self.reward[k] for k in range(4)])
    
    def _done(self):
        return self.done
    
    def _info(self):
        return {k: {} for k in range(4)}
    
    def _drawTile(self, player):
        if self.duplicate:
            return self.tileWall[player].pop()
        return self.tileWall.pop()
    
    def _canDrawTile(self, player):
        if self.duplicate:
            return bool(self.tileWall[player])
        return bool(self.tileWall)
    
    def _deal(self):
        self.hands = []
        self.packs = []
        for i in range(4):
            hand = []
            while len(hand) < 13:
                tile = self._drawTile(i)
                hand.append(tile)
            self.hands.append(hand)
            self.packs.append([])
            self.agents[i].request2obs(' '.join(['Deal', *hand]))
        self.curPlayer = 0
        self.drawAboutKong = False
        self._draw(self.curPlayer)
    
    def _draw(self, player):
        tile = self._drawTile(player)
        self.myWallLast = not self._canDrawTile(player)
        self.wallLast = not self._canDrawTile((player + 1) % 4)
        self.isAboutKong = self.drawAboutKong
        self.drawAboutKong = False
        self.state = 1
        self.curTile = tile
        for i in range(4):
            if i != player:
                self.agents[i].request2obs('Player %d Draw' % player)
        self.obs = {player : self.agents[player].request2obs('Draw %s' % tile)}
    
    def _discard(self, player, tile):
        if tile not in self.hands[player]: raise Error(f"_discard: Player {player} tried to discard '{tile}' but it's not in hand {self.hands[player]}")
        self.hands[player].remove(tile)
        self.shownTiles[tile] += 1
        self.wallLast = not self._canDrawTile((player + 1) % 4)
        self.curTile = tile
        self.state = 2
        self.agents[player].request2obs('Player %d Play %s' % (player, tile))
        self.obs = {i : self.agents[i].request2obs('Player %d Play %s' % (player, tile)) for i in range(4) if i != player}
    
    def _kong(self, player, tile):
        self.hands[player].append(self.curTile)
        if self.hands[player].count(tile) < 4: raise Error(f"_kong (Gang): Player {player} tried to kong '{tile}' but only has {self.hands[player].count(tile)} tiles, hand={self.hands[player]}")
        for i in range(4): self.hands[player].remove(tile)
        # offer: 0 for self, 123 for up/oppo/down
        self.packs[player].append(('GANG', tile, (player + 4 - self.curPlayer) % 4))
        self.shownTiles[tile] = 4
        self.curPlayer = player
        self.drawAboutKong = True
        self.isAboutKong = False
        for agent in self.agents:
            agent.request2obs('Player %d Gang' % player)
        self._draw(player)
        # self.reward[player] += 0.1
    
    def _pung(self, player, tile):
        self.hands[player].append(self.curTile)
        if self.hands[player].count(tile) < 3: raise Error(f"_pung (Peng): Player {player} tried to peng '{tile}' but only has {self.hands[player].count(tile)} tiles, hand={self.hands[player]}")
        for i in range(3): self.hands[player].remove(tile)
        # offer: 0 for self, 123 for up/oppo/down
        self.packs[player].append(('PENG', tile, (player + 4 - self.curPlayer) % 4))
        self.shownTiles[tile] += 2
        self.state = 0
        self.curPlayer = player
        for i in range(4):
            if i != player:
                self.agents[i].request2obs('Player %d Peng' % player)
        self.obs = {player : self.agents[player].request2obs('Player %d Peng' % player)}
        # self.reward[player] += 0.05
    
    def _chow(self, player, tile):
        self.hands[player].append(self.curTile)
        self.shownTiles[self.curTile] -= 1
        color = tile[0]
        num = int(tile[1])
        for i in range(-1, 2):
            t = color + str(num + i)
            if t not in self.hands[player]: raise Error(f"_chow (Chi): Player {player} tried to chi with middle tile '{tile}' but missing '{t}', hand={self.hands[player]}")
            self.hands[player].remove(t)
            self.shownTiles[t] += 1
        # offer: 123 for which tile is offered
        self.packs[player].append(('CHI', tile, int(self.curTile[1]) - num + 2))
        self.state = 0
        self.curPlayer = player
        for i in range(4):
            if i != player:
                self.agents[i].request2obs('Player %d Chi %s' % (player, tile))
        self.obs = {player : self.agents[player].request2obs('Player %d Chi %s' % (player, tile))}
        # self.reward[player] += 0.05
    
    def _concealedKong(self, player, tile):
        self.hands[player].append(self.curTile)
        if self.hands[player].count(tile) < 4: raise Error(f"_concealedKong (AnGang): Player {player} tried to angang '{tile}' but only has {self.hands[player].count(tile)} tiles, hand={self.hands[player]}")
        for i in range(4): self.hands[player].remove(tile)
        # offer: 0 for self, 123 for up/oppo/down
        self.packs[player].append(('GANG', tile, (player + 4 - self.curPlayer) % 4))
        self.shownTiles[tile] = 4
        self.curPlayer = player
        self.drawAboutKong = True
        self.isAboutKong = False
        for i in range(4):
            if i != player:
                self.agents[i].request2obs('Player %d AnGang' % player)
        self.agents[player].request2obs('Player %d AnGang %s' % (player, tile))
        self._draw(player)
        # self.reward[player] += 0.1
    
    def _promoteKong(self, player, tile):
        self.hands[player].append(self.curTile)
        idx = -1
        for i in range(len(self.packs[player])):
            if self.packs[player][i][0] == 'PENG' and self.packs[player][i][1] == tile:
                idx = i
        if idx < 0: raise Error(f"_promoteKong (BuGang): Player {player} tried to bugang '{tile}' but no matching PENG found, packs={self.packs[player]}, hand={self.hands[player]}")
        self.hands[player].remove(tile)
        offer = self.packs[player][idx][2]
        self.packs[player][idx] = ('GANG', tile, offer)
        self.shownTiles[tile] = 4
        self.state = 3
        self.curPlayer = player
        self.curTile = tile
        self.drawAboutKong = True
        self.isAboutKong = False
        self.agents[player].request2obs('Player %d BuGang %s' % (player, tile))
        self.obs = {i : self.agents[i].request2obs('Player %d BuGang %s' % (player, tile)) for i in range(4) if i != player}
        # self.reward[player] += 0.1
    
    def _checkMahjong(self, player, isSelfDrawn = False, isAboutKong = False):
        try:
            fans = MahjongFanCalculator(
                pack = tuple(self.packs[player]),
                hand = tuple(self.hands[player]),
                winTile = self.curTile,
                flowerCount = 0,
                isSelfDrawn = isSelfDrawn,
                is4thTile = (self.shownTiles[self.curTile] + isSelfDrawn) == 4,
                isAboutKong = isAboutKong,
                isWallLast = self.wallLast,
                seatWind = player,
                prevalentWind = self.prevalentWind,
                verbose = True
            )
            fanCnt = 0
            for fanPoint, cnt, fanName, fanNameEn in fans:
                fanCnt += fanPoint * cnt
            if fanCnt < 8: raise Error(f"_checkMahjong (Hu): Player {player} not enough fans (only {fanCnt}/8), hand={self.hands[player]}, pack={self.packs[player]}, winTile={self.curTile}")
            self.obs = {i : self.agents[i].request2obs('Player %d Hu' % player) for i in range(4)}
            # reward normalize
            self.reward = [-1] * 4
            if isSelfDrawn:
                self.reward[player] = ((8 + fanCnt) * 3 / 2) ** 0.5
            else:
                self.reward[player] = ((8 * 3 + fanCnt) / 2) ** 0.5
                self.reward[self.curPlayer] -= 1
            self.done = True
        except Exception as e:
            raise Error(f"_checkMahjong (Hu): Player {player} invalid win attempt - {type(e).__name__}: {str(e)}, hand={self.hands[player]}, pack={self.packs[player]}, winTile={self.curTile}, isSelfDrawn={isSelfDrawn}")
            
            