import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from transformers import get_cosine_schedule_with_warmup
from tqdm import tqdm


class PPO():
    def __init__(
        self,
        actor_critic,
        expert, 
        clip_param,
        ppo_epoch,
        num_mini_batch,
        num_iterations,
        value_loss_coef,
        entropy_coef,
        entropy_target,
        entropy_coef_alpha,
        kl_coef=0.1, 
        kl_target_start=0.005,
        kl_target_end=0.05,
        backbone_lr=None,
        actor_lr=None,
        critic_lr=None,
        eps=None,
        max_grad_norm=None,
        use_clipped_value_loss=True, 
        warmup_steps=2e3, 
        device_ids=None
    ):
        self.actor_critic = actor_critic
        self.expert = expert
        # Freeze expert parameters
        for param in self.expert.parameters():
            param.requires_grad = False
        self.device_ids = device_ids
        if self.device_ids is not None:
            self.actor_critic = torch.nn.DataParallel(self.actor_critic, device_ids=self.device_ids)
            self.expert = torch.nn.DataParallel(self.expert, device_ids=self.device_ids)

        self.clip_param = clip_param
        self.ppo_epoch = ppo_epoch
        self.num_mini_batch = num_mini_batch

        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.entropy_target = entropy_target
        self.entropy_coef_alpha = entropy_coef_alpha
        self.kl_coef = kl_coef
        self.kl_coef_upper = 1000.0
        self.kl_coef_lower = 0.01
        self.kl_target = kl_target_start
        self.kl_target_start = kl_target_start
        self.kl_target_end = kl_target_end

        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        
        self.warmup_steps = warmup_steps
        self.iterations = 0
        self.backbone_lr = backbone_lr
        self.actor_lr = actor_lr
        self.critic_lr = critic_lr
        self.optimizer = optim.Adam(self.get_grouped_parameters(actor_critic))
        self.total_steps = ppo_epoch * num_mini_batch * num_iterations
        self.lr_scheduler = get_cosine_schedule_with_warmup(
            self.optimizer, 
            num_warmup_steps=warmup_steps, 
            num_training_steps=self.total_steps
        )
        # self.freeze_non_critic_parameters()
        
    def unfreeze_non_critic_parameters(self):
        if isinstance(self.actor_critic, torch.nn.DataParallel):
            actor_critic = self.actor_critic.module
        else:
            actor_critic = self.actor_critic
        for param in actor_critic.base.backbone_parameters:
            param.requires_grad = True
        for param in actor_critic.base.actor_head_parameters:
            param.requires_grad = True

    def freeze_non_critic_parameters(self):
        if isinstance(self.actor_critic, torch.nn.DataParallel):
            actor_critic = self.actor_critic.module
        else:
            actor_critic = self.actor_critic
        for param in actor_critic.base.backbone_parameters:
            param.requires_grad = False
        for param in actor_critic.base.actor_head_parameters:
            param.requires_grad = False

    def get_grouped_parameters(self, model):
        return [
            {'params': model.base.backbone_parameters, 'lr': self.backbone_lr},
            {'params': model.base.actor_head_parameters, 'lr': self.actor_lr},
            {'params': model.base.critic_head_parameters, 'lr': self.critic_lr},
        ]

    def get_normalized_advantages(self, returns, value_preds, action_masks):
        advantages = returns - value_preds
        advantages_flatten = advantages.view(-1, advantages.shape[-1])
        action_masks_flatten = action_masks.view(-1, action_masks.shape[-1])
        active_num_actions = action_masks_flatten.sum(dim=-1)
        # only consider the advantages of the actions that are active
        # for those actions that are not active, the advantages are nearly zero
        # it will pollute the normalization
        mean = advantages_flatten[active_num_actions > 1].mean()
        std = advantages_flatten[active_num_actions > 1].std()
        print(f"Advantages mean: {mean}, std: {std}!!!!!!!!!!!!")
        advantages = (advantages - mean) / (std + 1e-5)
        return advantages
        

    def update(self, rollouts):
        advantages = self.get_normalized_advantages(
            rollouts.returns[:-1], 
            rollouts.value_preds[:-1], 
            rollouts.action_masks[:-1]
        )

        value_loss_epoch = 0
        action_loss_epoch = 0
        dist_entropy_epoch = 0
        kl_loss_epoch = 0
        kl_loss_list = []
        entropy_loss_list = []

        # PPO training phase: iterate over epochs with progress bar
        for e in tqdm(range(self.ppo_epoch), desc="PPO Epochs", leave=False, unit="epoch"):
            data_generator = rollouts.feed_forward_generator(advantages, self.num_mini_batch)

            for sample in data_generator:
                obs_batch, action_masks_batch, actions_batch, \
                    value_preds_batch, return_batch, masks_batch, old_action_log_probs_batch, \
                        adv_targ = sample

                # Figure out the steps that the agent can not act
                valid_action_batch = action_masks_batch.sum(dim=-1, keepdim=True) > 1 # [B, 1]
                valid_action_batch = valid_action_batch.float()
                num_valid_batchs = valid_action_batch.sum()
                # Reshape to do in a single forward pass for all steps
                values, action_log_probs, actor_logits, dist_entropy = self.actor_critic(
                    obs_batch, actions_batch, action_masks_batch
                )
                with torch.no_grad():
                    _, _, actor_expert_logits, _ = self.expert(
                        obs_batch, actions_batch, action_masks_batch
                    ) 

                ratio = torch.exp(action_log_probs - old_action_log_probs_batch) # [B, 1]
                surr1 = ratio * adv_targ # [B, 1]
                surr2 = torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param) * adv_targ # [B, 1]
                action_loss = -(torch.min(surr1, surr2) * valid_action_batch).sum() / (num_valid_batchs + 1e-5)

                if self.use_clipped_value_loss:
                    value_pred_clipped = value_preds_batch + \
                        (values - value_preds_batch).clamp(-self.clip_param, self.clip_param)
                    value_losses = (values - return_batch).pow(2)
                    value_losses_clipped = (value_pred_clipped - return_batch).pow(2)
                    value_loss = 0.5 * torch.max(value_losses, value_losses_clipped).mean()
                else:
                    value_loss = 0.5 * (return_batch - values).pow(2).mean()
                
                if isinstance(self.actor_critic, torch.nn.DataParallel):
                    actor_dist = self.actor_critic.module.dist(actor_logits)
                    expert_dist = self.expert.module.dist(actor_expert_logits)
                else: 
                    actor_dist = self.actor_critic.dist(actor_logits)
                    expert_dist = self.expert.dist(actor_expert_logits)
                kl_loss = torch.distributions.kl.kl_divergence(actor_dist, expert_dist).unsqueeze(-1) # [B, 1]
                kl_loss = (kl_loss * valid_action_batch).sum() / (num_valid_batchs + 1e-5)

                self.optimizer.zero_grad(set_to_none=True)
                dist_entropy = dist_entropy.unsqueeze(-1) # [B, 1]
                dist_entropy = (dist_entropy * valid_action_batch).sum() / (num_valid_batchs + 1e-5)
                loss = action_loss + value_loss * self.value_loss_coef - dist_entropy * self.entropy_coef + kl_loss * self.kl_coef
                # if self.iterations == self.warmup_steps:
                #     self.unfreeze_non_critic_parameters()
                # if self.iterations >= self.warmup_steps:
                #     loss += action_loss
                # if kl_loss is too large, break the training
                kl_loss_list.append(kl_loss.item())
                entropy_loss_list.append(dist_entropy.item())

                # if kl_loss > self.kl_target * 10:
                #     break 
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
                self.optimizer.step()
                self.lr_scheduler.step()
                self.iterations += 1
                self.kl_target = self.kl_target_start + (self.kl_target_end - self.kl_target_start) * self.iterations / self.total_steps

                value_loss_epoch += value_loss.item()
                action_loss_epoch += action_loss.item()
                dist_entropy_epoch += dist_entropy.item()
                kl_loss_epoch += kl_loss.item()

        average_kl_loss = np.mean(kl_loss_list)
        if average_kl_loss > self.kl_target * 1.5: 
            self.kl_coef = min(self.kl_coef * 2, self.kl_coef_upper)
        elif average_kl_loss < self.kl_target / 1.5:
            self.kl_coef = max(self.kl_coef / 2, self.kl_coef_lower)
        average_entropy_loss = np.mean(entropy_loss_list)
        self.entropy_coef += self.entropy_coef_alpha * (self.entropy_target - average_entropy_loss)
        self.entropy_coef = max(self.entropy_coef, 0.0)

        num_updates = self.ppo_epoch * self.num_mini_batch

        value_loss_epoch /= num_updates
        action_loss_epoch /= num_updates
        dist_entropy_epoch /= num_updates
        kl_loss_epoch /= num_updates

        return value_loss_epoch, action_loss_epoch, dist_entropy_epoch, kl_loss_epoch
