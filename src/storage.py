import torch
from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler


class RolloutStorage(object):
    def __init__(self, num_steps, num_actors, obs_shape, action_space):
        self.obs = torch.zeros(num_steps + 1, num_actors, *obs_shape, dtype=torch.uint8)
        self.rewards = torch.zeros(num_steps, num_actors, 1, dtype=torch.float32)
        self.value_preds = torch.zeros(num_steps + 1, num_actors, 1, dtype=torch.float32)
        self.returns = torch.zeros(num_steps + 1, num_actors, 1, dtype=torch.float32)
        self.action_log_probs = torch.zeros(num_steps, num_actors, 1, dtype=torch.float32)
        if action_space.__class__.__name__ == 'Discrete':
            action_shape = 1
        else:
            action_shape = action_space.shape[0]
        self.actions = torch.zeros(num_steps, num_actors, action_shape, dtype=torch.uint8)
        self.action_masks = torch.zeros(num_steps + 1, num_actors, action_space.n, dtype=torch.uint8)
        self.masks = torch.ones(num_steps + 1, num_actors, 1, dtype=torch.float32)

        # Masks that indicate whether it's a true terminal state
        # or time limit end state
        self.bad_masks = torch.ones(num_steps + 1, num_actors, 1, dtype=torch.float32)

        self.num_steps = num_steps
        self.step = 0
        self.device = 'cpu'

    def to(self, device):
        self.obs = self.obs.to(device)
        self.rewards = self.rewards.to(device)
        self.value_preds = self.value_preds.to(device)
        self.returns = self.returns.to(device)
        self.action_log_probs = self.action_log_probs.to(device)
        self.actions = self.actions.to(device)
        self.action_masks = self.action_masks.to(device)
        self.masks = self.masks.to(device)
        self.bad_masks = self.bad_masks.to(device)
        self.device = device

    def insert(self, obs, actions, action_masks, action_log_probs,
               value_preds, rewards, masks, bad_masks):
        """
        Args:
            obs: next observation Tensor of shape (num_envs * num_players, *shape)
            actions: current action Tensor of shape (num_envs * num_players, 1)
            action_masks: next action mask Tensor of shape (num_envs * num_players, action_space.n)
            action_log_probs: current action log probability Tensor of shape (num_envs * num_players, 1)
            value_preds: current value prediction Tensor of shape (num_envs * num_players, 1)
            rewards: current reward Tensor of shape (num_envs * num_players, 1)
            masks: next terminal mask Tensor of shape (num_envs * num_players, 1)
            bad_masks: next bad mask Tensor of shape (num_envs * num_players, 1)
        """
        # Helper function to move tensor to device only if needed
        # This avoids unnecessary .to() calls when tensor is already on the correct device
        def _to_device(tensor):
            if isinstance(tensor, torch.Tensor) and tensor.device != self.device:
                return tensor.to(self.device)
            return tensor
        
        self.obs[self.step + 1].copy_(_to_device(obs))
        self.actions[self.step].copy_(_to_device(actions))
        self.action_masks[self.step + 1].copy_(_to_device(action_masks))
        self.action_log_probs[self.step].copy_(_to_device(action_log_probs))
        self.value_preds[self.step].copy_(_to_device(value_preds))
        self.rewards[self.step].copy_(_to_device(rewards))
        self.masks[self.step + 1].copy_(_to_device(masks))
        self.bad_masks[self.step + 1].copy_(_to_device(bad_masks))

        self.step = (self.step + 1) % self.num_steps

    def after_update(self):
        self.obs[0].copy_(self.obs[-1])
        self.action_masks[0].copy_(self.action_masks[-1])
        self.masks[0].copy_(self.masks[-1])
        self.bad_masks[0].copy_(self.bad_masks[-1])

    def compute_returns(
        self,
        next_value,
        use_gae,
        gamma,
        gae_lambda,
    ):
        if use_gae:
            self.value_preds[-1] = next_value
            gae = 0
            for step in reversed(range(self.rewards.size(0))):
                delta = self.rewards[step] + gamma * self.value_preds[step + 1] * self.masks[step + 1] - self.value_preds[step]
                gae = delta + gamma * gae_lambda * self.masks[step + 1] * gae
                gae = gae * self.bad_masks[step + 1]
                self.returns[step] = gae + self.value_preds[step]
        else:
            self.returns[-1] = next_value
            for step in reversed(range(self.rewards.size(0))):
                self.returns[step] = (self.returns[step + 1] * \
                    gamma * self.masks[step + 1] + self.rewards[step]) * self.bad_masks[step + 1] \
                    + (1 - self.bad_masks[step + 1]) * self.value_preds[step]

    def feed_forward_generator(
        self,
        advantages,
        num_mini_batch=None,
        mini_batch_size=None
    ):
        num_steps, num_actors = self.rewards.size()[0:2]
        batch_size = num_actors * num_steps

        if mini_batch_size is None:
            assert batch_size >= num_mini_batch, (
                "PPO requires the number of processes ({}) "
                "* number of steps ({}) = {} "
                "to be greater than or equal to the number of PPO mini batches ({})."
                "".format(num_actors, num_steps, num_actors * num_steps,
                          num_mini_batch)
            )
            mini_batch_size = batch_size // num_mini_batch
        
        # print(f"feed_forward_generator: batch_size: {batch_size}, num_mini_batch: {num_mini_batch}, mini_batch_size: {mini_batch_size}")
        sampler = BatchSampler(
            SubsetRandomSampler(range(batch_size)),
            mini_batch_size,
            drop_last=True
        )
        for indices in sampler:
            obs_batch = self.obs[:-1].view(-1, *self.obs.size()[2:])[indices]
            action_masks_batch = self.action_masks[:-1].view(-1, *self.action_masks.shape[2:])[indices]
            actions_batch = self.actions.view(-1, self.actions.size(-1))[indices]
            value_preds_batch = self.value_preds[:-1].view(-1, 1)[indices]
            return_batch = self.returns[:-1].view(-1, 1)[indices]
            masks_batch = self.masks[:-1].view(-1, 1)[indices]
            old_action_log_probs_batch = self.action_log_probs.view(-1, 1)[indices]
            if advantages is None:
                adv_targ = None
            else:
                adv_targ = advantages.view(-1, 1)[indices]

            yield obs_batch, action_masks_batch, actions_batch, \
                value_preds_batch, return_batch, masks_batch, old_action_log_probs_batch, adv_targ
