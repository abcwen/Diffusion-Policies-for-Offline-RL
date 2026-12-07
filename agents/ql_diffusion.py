# Copyright 2022 Twitter, Inc and Zhendong Wang.
# SPDX-License-Identifier: Apache-2.0

import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR

from agents.diffusion import Diffusion
from agents.model import MLP
from agents.helpers import EMA


class Critic(nn.Module):
    """An ensemble of independently initialized state-action value networks."""

    def __init__(self, state_dim, action_dim, hidden_dim=256, num_ensemble=5):
        super(Critic, self).__init__()
        if num_ensemble < 2:
            raise ValueError("num_ensemble must be at least 2 to estimate ensemble disagreement.")

        self.num_ensemble = int(num_ensemble)
        self.q_models = nn.ModuleList([
            nn.Sequential(
                nn.Linear(state_dim + action_dim, hidden_dim),
                nn.Mish(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Mish(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Mish(),
                nn.Linear(hidden_dim, 1),
            )
            for _ in range(self.num_ensemble)
        ])

    def forward(self, state, action):
        """Return Q predictions with shape [num_ensemble, batch_size, 1]."""
        x = torch.cat([state, action], dim=-1)
        return torch.stack([q_model(x) for q_model in self.q_models], dim=0)

    def q_stats(self, state, action, lambda_lcb=1.0):
        """Return ensemble mean, population standard deviation, and LCB."""
        q_values = self.forward(state, action)
        q_mean = q_values.mean(dim=0)
        q_std = q_values.std(dim=0, unbiased=False)
        q_lcb = q_mean - lambda_lcb * q_std
        return q_mean, q_std, q_lcb

    def q_lcb(self, state, action, lambda_lcb=1.0):
        return self.q_stats(state, action, lambda_lcb)[2]


class Diffusion_QL(object):
    def __init__(self,
                 state_dim,
                 action_dim,
                 max_action,
                 device,
                 discount,
                 tau,
                 max_q_backup=False,
                 eta=1.0,
                 beta_schedule='linear',
                 n_timesteps=100,
                 ema_decay=0.995,
                 step_start_ema=1000,
                 update_ema_every=5,
                 lr=3e-4,
                 lr_decay=False,
                 lr_maxt=1000,
                 grad_norm=1.0,
                 num_ensemble=5,
                 lambda_lcb=1.0,
                 ):

        if num_ensemble < 2:
            raise ValueError("num_ensemble must be at least 2.")
        if lambda_lcb < 0:
            raise ValueError("lambda_lcb must be non-negative.")

        self.model = MLP(state_dim=state_dim, action_dim=action_dim, device=device)

        self.actor = Diffusion(
            state_dim=state_dim,
            action_dim=action_dim,
            model=self.model,
            max_action=max_action,
            beta_schedule=beta_schedule,
            n_timesteps=n_timesteps,
        ).to(device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)

        self.lr_decay = lr_decay
        self.grad_norm = grad_norm

        self.step = 0
        self.step_start_ema = step_start_ema
        self.ema = EMA(ema_decay)
        self.ema_model = copy.deepcopy(self.actor)
        self.update_ema_every = update_ema_every

        self.num_ensemble = int(num_ensemble)
        self.lambda_lcb = float(lambda_lcb)
        self.critic = Critic(
            state_dim,
            action_dim,
            num_ensemble=self.num_ensemble,
        ).to(device)
        self.critic_target = copy.deepcopy(self.critic)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=3e-4)

        if lr_decay:
            self.actor_lr_scheduler = CosineAnnealingLR(self.actor_optimizer, T_max=lr_maxt, eta_min=0.)
            self.critic_lr_scheduler = CosineAnnealingLR(self.critic_optimizer, T_max=lr_maxt, eta_min=0.)

        self.state_dim = state_dim
        self.max_action = max_action
        self.action_dim = action_dim
        self.discount = discount
        self.tau = tau
        self.eta = eta
        self.device = device
        self.max_q_backup = max_q_backup

    def step_ema(self):
        if self.step < self.step_start_ema:
            return
        self.ema.update_model_average(self.ema_model, self.actor)

    def train(self, replay_buffer, iterations, batch_size=100, log_writer=None):
        metric = {
            'bc_loss': [],
            'ql_loss': [],
            'actor_loss': [],
            'critic_loss': [],
            'q_mean': [],
            'q_std': [],
            'q_lcb': [],
            'target_q': [],
        }

        for _ in range(iterations):
            state, action, next_state, reward, not_done = replay_buffer.sample(batch_size)

            # Q-function training: all ensemble members regress to one
            # conservative target computed from the target ensemble.
            current_q_values = self.critic(state, action)

            with torch.no_grad():
                if self.max_q_backup:
                    num_next_actions = 10
                    next_state_rpt = torch.repeat_interleave(
                        next_state, repeats=num_next_actions, dim=0
                    )
                    next_action_rpt = self.ema_model(next_state_rpt)
                    next_q_lcb = self.critic_target.q_lcb(
                        next_state_rpt,
                        next_action_rpt,
                        self.lambda_lcb,
                    )
                    next_q_lcb = next_q_lcb.reshape(
                        batch_size, num_next_actions, 1
                    ).max(dim=1).values
                else:
                    next_action = self.ema_model(next_state)
                    next_q_lcb = self.critic_target.q_lcb(
                        next_state,
                        next_action,
                        self.lambda_lcb,
                    )

                target_q = reward + not_done * self.discount * next_q_lcb

            # Mean over ensemble members keeps the loss scale independent
            # of the chosen ensemble size.
            critic_loss = F.mse_loss(
                current_q_values,
                target_q.unsqueeze(0).expand_as(current_q_values),
            )

            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            if self.grad_norm > 0:
                critic_grad_norms = nn.utils.clip_grad_norm_(
                    self.critic.parameters(),
                    max_norm=self.grad_norm,
                    norm_type=2,
                )
            self.critic_optimizer.step()

            # Keep diffusion behavior cloning and use the same ensemble
            # LCB for policy improvement.
            bc_loss = self.actor.loss(action, state)
            new_action = self.actor(state)

            # Freeze Q parameters but retain gradients from Q to new_action.
            for param in self.critic.parameters():
                param.requires_grad_(False)

            q_mean, q_std, q_lcb = self.critic.q_stats(
                state,
                new_action,
                self.lambda_lcb,
            )
            q_scale = q_mean.abs().mean().detach().clamp_min(1e-6)
            q_loss = -q_lcb.mean() / q_scale
            actor_loss = bc_loss + self.eta * q_loss

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            if self.grad_norm > 0:
                actor_grad_norms = nn.utils.clip_grad_norm_(
                    self.actor.parameters(),
                    max_norm=self.grad_norm,
                    norm_type=2,
                )
            self.actor_optimizer.step()

            for param in self.critic.parameters():
                param.requires_grad_(True)

            # Update target networks.
            if self.step % self.update_ema_every == 0:
                self.step_ema()

            for param, target_param in zip(
                self.critic.parameters(),
                self.critic_target.parameters(),
            ):
                target_param.data.copy_(
                    self.tau * param.data + (1 - self.tau) * target_param.data
                )

            self.step += 1

            if log_writer is not None:
                if self.grad_norm > 0:
                    log_writer.add_scalar(
                        'Actor Grad Norm', actor_grad_norms.max().item(), self.step
                    )
                    log_writer.add_scalar(
                        'Critic Grad Norm', critic_grad_norms.max().item(), self.step
                    )
                log_writer.add_scalar('BC Loss', bc_loss.item(), self.step)
                log_writer.add_scalar('QL Loss', q_loss.item(), self.step)
                log_writer.add_scalar('Critic Loss', critic_loss.item(), self.step)
                log_writer.add_scalar('Target_Q Mean', target_q.mean().item(), self.step)
                log_writer.add_scalar('Ensemble Q Mean', q_mean.mean().item(), self.step)
                log_writer.add_scalar('Ensemble Q Std', q_std.mean().item(), self.step)
                log_writer.add_scalar('Ensemble Q LCB', q_lcb.mean().item(), self.step)

            metric['actor_loss'].append(actor_loss.item())
            metric['bc_loss'].append(bc_loss.item())
            metric['ql_loss'].append(q_loss.item())
            metric['critic_loss'].append(critic_loss.item())
            metric['q_mean'].append(q_mean.mean().item())
            metric['q_std'].append(q_std.mean().item())
            metric['q_lcb'].append(q_lcb.mean().item())
            metric['target_q'].append(target_q.mean().item())

        if self.lr_decay:
            self.actor_lr_scheduler.step()
            self.critic_lr_scheduler.step()

        return metric

    def sample_action(self, state):
        state = torch.FloatTensor(state.reshape(1, -1)).to(self.device)
        state_rpt = torch.repeat_interleave(state, repeats=50, dim=0)
        with torch.no_grad():
            action = self.actor.sample(state_rpt)
            q_value = self.critic_target.q_lcb(
                state_rpt,
                action,
                self.lambda_lcb,
            ).flatten()
            probabilities = F.softmax(q_value, dim=0)
            idx = torch.multinomial(probabilities, 1)
        return action[idx].cpu().data.numpy().flatten()

    def save_model(self, dir, id=None):
        if id is not None:
            actor_path = f'{dir}/actor_{id}.pth'
            critic_path = f'{dir}/critic_{id}.pth'
        else:
            actor_path = f'{dir}/actor.pth'
            critic_path = f'{dir}/critic.pth'

        torch.save(self.actor.state_dict(), actor_path)
        torch.save(
            {
                'critic': self.critic.state_dict(),
                'critic_target': self.critic_target.state_dict(),
                'num_ensemble': self.num_ensemble,
                'lambda_lcb': self.lambda_lcb,
            },
            critic_path,
        )

    def load_model(self, dir, id=None):
        if id is not None:
            actor_path = f'{dir}/actor_{id}.pth'
            critic_path = f'{dir}/critic_{id}.pth'
        else:
            actor_path = f'{dir}/actor.pth'
            critic_path = f'{dir}/critic.pth'

        self.actor.load_state_dict(torch.load(actor_path, map_location=self.device))
        checkpoint = torch.load(critic_path, map_location=self.device)

        if isinstance(checkpoint, dict) and 'critic' in checkpoint:
            self.critic.load_state_dict(checkpoint['critic'])
            if 'critic_target' in checkpoint:
                self.critic_target.load_state_dict(checkpoint['critic_target'])
            else:
                self.critic_target.load_state_dict(self.critic.state_dict())
        else:
            self.critic.load_state_dict(checkpoint)
            self.critic_target.load_state_dict(self.critic.state_dict())
