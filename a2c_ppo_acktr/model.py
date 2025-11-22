import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from a2c_ppo_acktr.distributions import Bernoulli, DiagGaussian
from torch.distributions import Categorical
from a2c_ppo_acktr.utils import init


class Flatten(nn.Module):
    def forward(self, x):
        return x.view(x.size(0), -1)


class Policy(nn.Module):
    def __init__(self, obs_shape, action_space, base=None, base_kwargs=None):
        super(Policy, self).__init__()
        if base_kwargs is None:
            base_kwargs = {}
        if base is None:
            base = ResnetBase

        self.base = base(obs_shape[0], **base_kwargs)

        if action_space.__class__.__name__ == "Discrete":
            num_outputs = action_space.n
            self.dist = lambda logits: Categorical(logits=logits)
        elif action_space.__class__.__name__ == "Box":
            num_outputs = action_space.shape[0]
            self.dist = DiagGaussian(self.base.output_size, num_outputs)
        elif action_space.__class__.__name__ == "MultiBinary":
            num_outputs = action_space.shape[0]
            self.dist = Bernoulli(self.base.output_size, num_outputs)
        else:
            raise NotImplementedError

    @property
    def is_recurrent(self):
        return self.base.is_recurrent

    @property
    def recurrent_hidden_state_size(self):
        """Size of rnn_hx."""
        return self.base.recurrent_hidden_state_size

    def forward(self, inputs, rnn_hxs, masks, action_mask=None):
        raise NotImplementedError

    def act(self, inputs, rnn_hxs, masks, deterministic=False, action_mask=None):
        value, actor_features, rnn_hxs = self.base(inputs, rnn_hxs, masks, action_mask)
        dist = self.dist(actor_features)

        if deterministic:
            action = dist.mode()
        else:
            action = dist.sample()

        action_log_probs = dist.log_prob(action)
        dist_entropy = dist.entropy().mean()

        return value, action, action_log_probs, rnn_hxs

    def get_value(self, inputs, rnn_hxs, masks, action_mask=None):
        value, _, _ = self.base(inputs, rnn_hxs, masks, action_mask)
        return value

    def evaluate_actions(self, inputs, rnn_hxs, masks, action, action_mask=None):
        value, actor_features, rnn_hxs = self.base(inputs, rnn_hxs, masks, action_mask)
        dist = self.dist(actor_features)
        if action.shape[-1] == 1 : 
            action = action.squeeze(-1)
        action_log_probs = dist.log_prob(action)
        dist_entropy = dist.entropy().mean()

        return value, action_log_probs.unsqueeze(-1), dist, dist_entropy, rnn_hxs


class NNBase(nn.Module):
    def __init__(self, recurrent, recurrent_input_size, hidden_size):
        super(NNBase, self).__init__()

        self._hidden_size = hidden_size
        self._recurrent = recurrent

        if recurrent:
            self.gru = nn.GRU(recurrent_input_size, hidden_size)
            for name, param in self.gru.named_parameters():
                if 'bias' in name:
                    nn.init.constant_(param, 0)
                elif 'weight' in name:
                    nn.init.orthogonal_(param)

    @property
    def is_recurrent(self):
        return self._recurrent

    @property
    def recurrent_hidden_state_size(self):
        if self._recurrent:
            return self._hidden_size
        return 1

    @property
    def output_size(self):
        return self._hidden_size

    def _forward_gru(self, x, hxs, masks):
        if x.size(0) == hxs.size(0):
            x, hxs = self.gru(x.unsqueeze(0), (hxs * masks).unsqueeze(0))
            x = x.squeeze(0)
            hxs = hxs.squeeze(0)
        else:
            # x is a (T, N, -1) tensor that has been flatten to (T * N, -1)
            N = hxs.size(0)
            T = int(x.size(0) / N)

            # unflatten
            x = x.view(T, N, x.size(1))

            # Same deal with masks
            masks = masks.view(T, N)

            # Let's figure out which steps in the sequence have a zero for any agent
            # We will always assume t=0 has a zero in it as that makes the logic cleaner
            has_zeros = ((masks[1:] == 0.0) \
                            .any(dim=-1)
                            .nonzero()
                            .squeeze()
                            .cpu())

            # +1 to correct the masks[1:]
            if has_zeros.dim() == 0:
                # Deal with scalar
                has_zeros = [has_zeros.item() + 1]
            else:
                has_zeros = (has_zeros + 1).numpy().tolist()

            # add t=0 and t=T to the list
            has_zeros = [0] + has_zeros + [T]

            hxs = hxs.unsqueeze(0)
            outputs = []
            for i in range(len(has_zeros) - 1):
                # We can now process steps that don't have any zeros in masks together!
                # This is much faster
                start_idx = has_zeros[i]
                end_idx = has_zeros[i + 1]

                rnn_scores, hxs = self.gru(
                    x[start_idx:end_idx],
                    hxs * masks[start_idx].view(1, -1, 1))

                outputs.append(rnn_scores)

            # assert len(outputs) == T
            # x is a (T, N, -1) tensor
            x = torch.cat(outputs, dim=0)
            # flatten
            x = x.view(T * N, -1)
            hxs = hxs.squeeze(0)

        return x, hxs


class CNNBase(NNBase):
    def __init__(self, num_inputs, recurrent=False, hidden_size=512):
        super(CNNBase, self).__init__(recurrent, hidden_size, hidden_size)

        init_ = lambda m: init(m, nn.init.orthogonal_, lambda x: nn.init.
                               constant_(x, 0), nn.init.calculate_gain('relu'))

        self.main = nn.Sequential(
            init_(nn.Conv2d(num_inputs, 32, 8, stride=4)), nn.ReLU(),
            init_(nn.Conv2d(32, 64, 4, stride=2)), nn.ReLU(),
            init_(nn.Conv2d(64, 32, 3, stride=1)), nn.ReLU(), Flatten(),
            init_(nn.Linear(32 * 7 * 7, hidden_size)), nn.ReLU())

        init_ = lambda m: init(m, nn.init.orthogonal_, lambda x: nn.init.
                               constant_(x, 0))

        self.critic_linear = init_(nn.Linear(hidden_size, 1))

        self.train()

    def forward(self, inputs, rnn_hxs, masks):
        x = self.main(inputs / 255.0)

        if self.is_recurrent:
            x, rnn_hxs = self._forward_gru(x, rnn_hxs, masks)

        return self.critic_linear(x), x, rnn_hxs


class MLPBase(NNBase):
    def __init__(self, num_inputs, recurrent=False, hidden_size=64):
        super(MLPBase, self).__init__(recurrent, num_inputs, hidden_size)

        if recurrent:
            num_inputs = hidden_size

        init_ = lambda m: init(m, nn.init.orthogonal_, lambda x: nn.init.
                               constant_(x, 0), np.sqrt(2))

        self.actor = nn.Sequential(
            init_(nn.Linear(num_inputs, hidden_size)), nn.Tanh(),
            init_(nn.Linear(hidden_size, hidden_size)), nn.Tanh())

        self.critic = nn.Sequential(
            init_(nn.Linear(num_inputs, hidden_size)), nn.Tanh(),
            init_(nn.Linear(hidden_size, hidden_size)), nn.Tanh())

        self.critic_linear = init_(nn.Linear(hidden_size, 1))

        self.train()

    def forward(self, inputs, rnn_hxs, masks):
        x = inputs

        if self.is_recurrent:
            x, rnn_hxs = self._forward_gru(x, rnn_hxs, masks)

        hidden_critic = self.critic(x)
        hidden_actor = self.actor(x)

        return self.critic_linear(hidden_critic), hidden_actor, rnn_hxs


class ResBlock(nn.Module):
    ''' residual block'''
    def __init__(self, in_channel, out_channel, H, W, stride = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channel, out_channel, kernel_size = 3, padding = 1, stride = stride)
        self.conv2 = nn.Conv2d(out_channel, out_channel, kernel_size = 3, padding = 1)
        self.ln1 = nn.LayerNorm((out_channel, H, W))
        self.ln2 = nn.LayerNorm((out_channel, H, W))
        # 2. if in_channel != out_channel or stride != 1, deifine 1x1 convolution layer to change the channel or size. 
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

class ResnetModel(nn.Module):

    def __init__(self):
        nn.Module.__init__(self)
        super(ResnetModel, self).__init__()
        self._convs = nn.Sequential(
            nn.Conv2d(174, 256, 1, bias=False),
            *(ResBlock(256, 256, 4, 9) for i in range(18)),
            nn.LayerNorm((256, 4, 9)), 
            nn.ReLU(True),
            nn.Conv2d(256, 128, 1, bias=False),
            nn.LayerNorm((128, 4, 9)), 
            nn.ReLU(True),
            nn.Conv2d(128, 64, 1, bias=False),
            nn.LayerNorm((64, 4, 9)), 
            nn.ReLU(True),
            nn.Flatten()
        )
        self._logits = nn.Sequential(
            nn.Linear(64 * 4 * 9, 512),
            nn.ReLU(True),
            nn.Linear(512, 236)
        )
        self._value_branch = nn.Sequential(
            nn.Linear(64 * 4 * 9, 512),
            nn.ReLU(True),
            nn.Linear(512, 1)
        )
        self._hidden = None

        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)

    def forward(self, input_dict):
        obs = input_dict["observation"].float()
        action_mask = input_dict["action_mask"].float()
        self._hidden = self._convs(obs)
        action_logits = self._logits(self._hidden)
        value = self._value_branch(self._hidden)
        action_mask = action_mask.float()
        inf_mask = torch.clamp(torch.log(action_mask), -1e38, 1e38)
        return action_logits + inf_mask, value

    def value_function(self):
        assert self._hidden is not None, "must call forward() first"
        return torch.squeeze(self._value_branch(self._hidden), 1)


class ResnetBase(NNBase):
    def __init__(self, num_inputs, recurrent=False, hidden_size=512):
        super(ResnetBase, self).__init__(recurrent, hidden_size, hidden_size)

        self._convs = nn.Sequential(
            nn.Conv2d(num_inputs, 256, 1, bias=False),
            *(ResBlock(256, 256, 4, 9) for i in range(18)),
            nn.LayerNorm((256, 4, 9)), 
            nn.ReLU(True),
            nn.Conv2d(256, 128, 1, bias=False),
            nn.LayerNorm((128, 4, 9)), 
            nn.ReLU(True),
            nn.Conv2d(128, 64, 1, bias=False),
            nn.LayerNorm((64, 4, 9)), 
            nn.ReLU(True),
            nn.Flatten()
        )
        self._logits = nn.Sequential(
            nn.Linear(64 * 4 * 9, 512),
            nn.ReLU(True),
            nn.Linear(512, 236)
        )
        self._value_branch = nn.Sequential(
            nn.Linear(64 * 4 * 9, 512),
            nn.ReLU(True),
            nn.Linear(512, 1)
        )

        self.train()

    def forward(self, inputs, rnn_hxs, masks, action_mask):
        x = self._convs(inputs)

        if self.is_recurrent:
            x, rnn_hxs = self._forward_gru(x, rnn_hxs, masks)

        action_logits = self._logits(x)
        values = self._value_branch(x)
        action_mask = action_mask.float()
        inf_mask = torch.clamp(torch.log(action_mask), -1e38, 1e38)
        return values, action_logits + inf_mask, rnn_hxs
    
