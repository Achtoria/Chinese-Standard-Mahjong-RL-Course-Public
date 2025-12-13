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


class Mish(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x * torch.tanh(F.softplus(x))


class ChannelAttention(nn.Module):
    """
    Channel Attention Module as seen in Mortal.
    Uses both Average Pooling and Max Pooling.
    """
    def __init__(self, channels, ratio=16):
        super().__init__()
        self.shared_mlp = nn.Sequential(
            nn.Linear(channels, channels // ratio, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // ratio, channels, bias=False),
        )

    def forward(self, x):
        # x: (B, C, H, W) for 2D or (B, C, L) for 1D
        # We assume 2D input (B, C, 4, 9) here, so we pool over spatial dims (-1, -2)
        
        # Global Average Pooling
        avg_out = self.shared_mlp(x.mean(dim=(2, 3)))
        # Global Max Pooling
        max_out = self.shared_mlp(x.amax(dim=(2, 3)))
        
        weight = (avg_out + max_out).sigmoid()
        # Reshape for broadcasting: (B, C, 1, 1)
        weight = weight.unsqueeze(-1).unsqueeze(-1)
        
        return x * weight


class ResBlock(nn.Module):
    ''' Residual block with Mortal-style improvements (Mish, Enhanced SE) '''
    def __init__(self, in_channel, out_channel, H, W, stride=1, use_se=True):
        super().__init__()
        
        # Main path
        self.conv1 = nn.Conv2d(in_channel, out_channel, kernel_size=3, padding=1, stride=stride, bias=False)
        self.bn1 = nn.LayerNorm((out_channel, H, W)) # Using LayerNorm as in original code, but Mortal uses BatchNorm. 
                                                     # Keeping LayerNorm for compatibility with small batches or preference.
        self.actv = Mish() # Using Mish instead of ReLU
        
        self.conv2 = nn.Conv2d(out_channel, out_channel, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.LayerNorm((out_channel, H, W))
        
        self.use_se = use_se
        if self.use_se:
            self.ca = ChannelAttention(out_channel)
        
        # Shortcut path
        if in_channel != out_channel or stride != 1:
            self.conv3 = nn.Conv2d(in_channel, out_channel, kernel_size=3, padding=1, stride=stride, bias=False)
        else:
            self.conv3 = None

    def forward(self, x):
        identity = x
        if self.conv3:
            identity = self.conv3(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.actv(out)

        out = self.conv2(out)
        out = self.bn2(out)
        
        if self.use_se:
            out = self.ca(out)

        out += identity
        out = self.actv(out)
        return out


class ResnetBase(nn.Module):
    def __init__(self, num_inputs, num_outputs, hidden_size=512, num_blocks=20):
        super(ResnetBase, self).__init__()

        # Initial Convolution
        self.conv_in = nn.Sequential(
            nn.Conv2d(num_inputs, 256, kernel_size=3, padding=1, bias=False),
            nn.LayerNorm((256, 4, 9)),
            Mish()
        )
        
        # Residual Blocks
        # Mortal uses ResNet-50 style or deeper. Here we use a stack of BasicBlocks.
        # Increased depth slightly to 20 blocks.
        blocks = []
        for _ in range(num_blocks):
            blocks.append(ResBlock(256, 256, 4, 9, use_se=True))
        self.blocks = nn.Sequential(*blocks)

        # Output Convolution / Feature Aggregation
        self.conv_out = nn.Sequential(
             nn.Conv2d(256, 128, 1, bias=False),
             nn.LayerNorm((128, 4, 9)),
             Mish(),
             nn.Conv2d(128, 64, 1, bias=False),
             nn.LayerNorm((64, 4, 9)),
             Mish(),
             nn.Flatten()
        )
        
        # Policy Head
        self.policy_head = nn.Sequential(
            nn.Linear(64 * 4 * 9, 1024), # Increased width
            Mish(),
            nn.Linear(1024, num_outputs)
        )
        
        # Value Head
        self.value_head = nn.Sequential(
            nn.Linear(64 * 4 * 9, 512),
            Mish(),
            nn.Linear(512, 1)
        )

        self.train()

    @property
    def backbone_parameters(self):
        return list(self.conv_in.parameters()) + list(self.blocks.parameters()) + list(self.conv_out.parameters())
    
    @property
    def actor_head_parameters(self):
        return self.policy_head.parameters()
    
    @property
    def critic_head_parameters(self):
        return self.value_head.parameters()

    def forward(self, inputs, action_mask):
        inputs = inputs.float()
        x = self.conv_in(inputs)
        x = self.blocks(x)
        features = self.conv_out(x)

        action_logits = self.policy_head(features)
        values = self.value_head(features)
        
        action_mask = action_mask.float()
        inf_mask = torch.clamp(torch.log(action_mask), -1e38, 1e38)
        
        return values, action_logits + inf_mask
