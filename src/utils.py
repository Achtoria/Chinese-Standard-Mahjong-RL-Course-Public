import glob
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

# Get a render function
def get_render_func(venv):
    if hasattr(venv, 'envs'):
        return venv.envs[0].render
    elif hasattr(venv, 'venv'):
        return get_render_func(venv.venv)
    elif hasattr(venv, 'env'):
        return get_render_func(venv.env)

    return None

class AddBias(nn.Module):
    def __init__(self, bias):
        super(AddBias, self).__init__()
        self._bias = nn.Parameter(bias.unsqueeze(1))

    def forward(self, x):
        if x.dim() == 2:
            bias = self._bias.t().view(1, -1)
        else:
            bias = self._bias.t().view(1, -1, 1, 1)

        return x + bias


def update_linear_schedule(optimizer, epoch, total_num_epochs, initial_lr):
    """Decreases the learning rate linearly"""
    lr = initial_lr - (initial_lr * (epoch / float(total_num_epochs)))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def init(module, weight_init, bias_init, gain=1):
    weight_init(module.weight.data, gain=gain)
    bias_init(module.bias.data)
    return module


def cleanup_log_dir(log_dir):
    try:
        os.makedirs(log_dir)
    except OSError:
        files = glob.glob(os.path.join(log_dir, '*.monitor.csv'))
        for f in files:
            os.remove(f)

class MaskedLabelSmoothingLoss(nn.Module):
    def __init__(self, smoothing=0.1):
        """
        Args:
            smoothing (float): Smoothing coefficient epsilon
        """
        super(MaskedLabelSmoothingLoss, self).__init__()
        self.smoothing = smoothing

    def forward(self, logits, target, action_mask):
        """
        Args:
            logits: [Batch, Num_Actions] Model output (not passed through Softmax)
            target: [Batch] True label index (Long)
            action_mask: [Batch, Num_Actions] 0/1 mask
        """
        assert torch.all(action_mask.gather(1, target.unsqueeze(1)) == 1), "target is not a valid action"
        # 1. Ensure Logits output small value for illegal actions to prevent probability after Softmax
        # Note: Here we assume action_mask is 0/1 format
        # If the model has already done mask, doing it again is also fine, double protection
        masked_logits = logits.masked_fill(action_mask == 0, -1e9)
        
        # 2. Calculate Log Softmax
        # log_probs: [Batch, Num_Actions]
        log_probs = F.log_softmax(masked_logits, dim=-1)

        # 3. Calculate Hard Label Loss (Standard CrossEntropy part)
        # Corresponding formula: -(1 - epsilon) * log p(y)
        # F.nll_loss accepts log_probs and target
        hard_loss = F.nll_loss(log_probs, target)

        # 4. Calculate Soft Label Loss (Uniform distribution part)
        # Corresponding formula: -epsilon * (1/N_valid) * sum(log p(i) * mask_i)
        # Calculate how many valid actions each sample has
        valid_count = action_mask.sum(dim=-1) # [Batch]
        
        # Only log_prob of valid actions are involved in calculation
        # Note: The mask of illegal actions is 0, the product is 0, and it will not affect sum
        soft_loss = -(log_probs * action_mask).sum(dim=-1) / valid_count # [Batch]
        soft_loss = soft_loss.mean() # Batch average

        # 5. Combine Loss
        loss = (1.0 - self.smoothing) * hard_loss + self.smoothing * soft_loss
        
        return loss