import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.distributions import Bernoulli, DiagGaussian
from torch.distributions import Categorical
from src.utils import init


class Flatten(nn.Module):
    def forward(self, x):
        return x.view(x.size(0), -1)


class Policy(nn.Module):
    def __init__(self, obs_shape, action_space, base=None, base_kwargs=None, temp_start=1.5, temp_decay_steps=100):
        super(Policy, self).__init__()
        if base_kwargs is None:
            base_kwargs = {}
        if base is None:
            base = ResnetBase

        self.base = base(obs_shape[0], action_space.n, **base_kwargs)
        self.dist = lambda logits: Categorical(logits=logits)
        self.temp_start = temp_start
        self.temp_decay_steps = temp_decay_steps
        self.temp = temp_start
        self.step = 0

    def update_temp(self):
        self.step += 1
        if self.step > self.temp_decay_steps:
            self.temp = 1.0
        else:
            self.temp = self.temp_start + (1.0 - self.temp_start) * self.step / self.temp_decay_steps

    def act(self, inputs, deterministic=False, action_mask=None):
        value, actor_logits = self.base(inputs, action_mask)
        dist = self.dist(actor_logits / self.temp)

        if deterministic:
            action = dist.mode
        else:
            action = dist.sample()
        action_log_probs = dist.log_prob(action)

        return value, action, action_log_probs

    def get_value(self, inputs, action_mask=None):
        value, _ = self.base(inputs, action_mask)
        return value

    def forward(self, inputs, action, action_mask=None):
        value, actor_logits = self.base(inputs, action_mask)
        dist = self.dist(actor_logits / self.temp)
        if action.shape[-1] == 1 : 
            action = action.squeeze(-1)
        action_log_probs = dist.log_prob(action)
        dist_entropy = dist.entropy()

        return value, action_log_probs.unsqueeze(-1), actor_logits, dist_entropy


class ResBlock(nn.Module):
    ''' residual block'''
    def __init__(self, in_channel, out_channel, H, W, stride = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channel, out_channel, kernel_size = 3, padding = 1, stride = stride)
        self.conv2 = nn.Conv2d(out_channel, out_channel, kernel_size = 3, padding = 1)
        self.ln1 = nn.LayerNorm((out_channel, H, W))
        self.ln2 = nn.LayerNorm((out_channel, H, W))
        # 2. if in_channel != out_channel or stride != 1, define 1x1 convolution layer to change the channel or size. 
        if in_channel != out_channel or stride != 1 : 
            self.conv3 = nn.Conv2d(in_channel, out_channel, kernel_size = 3, padding = 1, stride = stride)
        else : 
            self.conv3 = None 

    def forward(self, x: torch.Tensor):
        y = F.relu(self.ln1(self.conv1(x)))
        y = self.ln2(self.conv2(y))
        if self.conv3 : 
            x = self.conv3(x)
        y += x
        y = F.relu(y)
        return y


class ResnetBase(nn.Module):
    def __init__(self, num_inputs, num_outputs, hidden_size=512):
        super(ResnetBase, self).__init__()

        self._convs = nn.Sequential(
            nn.Conv2d(num_inputs, 256, 1, bias=False),
            *(ResBlock(256, 256, 4, 9) for i in range(18)),
            nn.LayerNorm((256, 4, 9)), 
            nn.ReLU(),
            nn.Conv2d(256, 128, 1, bias=False),
            nn.LayerNorm((128, 4, 9)), 
            nn.ReLU(),
            nn.Conv2d(128, 64, 1, bias=False),
            nn.LayerNorm((64, 4, 9)), 
            nn.ReLU(),
            nn.Flatten()
        )
        self._logits = nn.Sequential(
            nn.Linear(64 * 4 * 9, 512),
            nn.ReLU(),
            nn.Linear(512, num_outputs)
        )
        self._value_branch = nn.Sequential(
            nn.Linear(64 * 4 * 9, 512),
            nn.ReLU(),
            nn.Linear(512, 1)
        )

        self.train()

    @property
    def backbone_parameters(self):
        return self._convs.parameters()
    
    @property
    def actor_head_parameters(self):
        return self._logits.parameters()
    
    @property
    def critic_head_parameters(self):
        return self._value_branch.parameters()

    def forward(self, inputs, action_mask):
        inputs = inputs.float()
        x = self._convs(inputs)

        action_logits = self._logits(x)
        values = self._value_branch(x)
        action_mask = action_mask.float()
        inf_mask = torch.clamp(torch.log(action_mask), -1e38, 1e38)
        return values, action_logits + inf_mask
