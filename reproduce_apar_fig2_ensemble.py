#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""APAR Fig. 2 reproduction with an independent deterministic Q ensemble.

This script reproduces the training-time target-Q dispersion analysis on the
three HalfCheetah D4RL v2 datasets. MC Dropout is not used. Each ensemble
member is a separately initialized deterministic Q network. The plotted
statistic is the population standard deviation across target ensemble members
for each dataset (s,a), averaged over the minibatch and logging interval.

The paper does not specify every implementation hyperparameter. See --help
and config.json for explicit reproduction settings. No final normalized
return is required; the primary output is sigma_Q versus training steps.
"""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DATASETS = [
    "halfcheetah-medium-replay-v2",
    "halfcheetah-medium-v2",
    "halfcheetah-medium-expert-v2",
]
LABELS = {
    "halfcheetah-medium-v2": "medium",
    "halfcheetah-medium-replay-v2": "medium-replay",
    "halfcheetah-medium-expert-v2": "medium-expert",
}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def soft_update(source, target, tau):
    with torch.no_grad():
        for p, pt in zip(source.parameters(), target.parameters()):
            pt.mul_(1.0 - tau).add_(tau * p)


def freeze(module, frozen):
    for p in module.parameters():
        p.requires_grad_(not frozen)


class OfflineBuffer:
    def __init__(self, env_name, device):
        import gym
        import d4rl
        env = gym.make(env_name)
        self.max_action = float(np.asarray(env.action_space.high).reshape(-1)[0])
        data = d4rl.qlearning_dataset(env)
        env.close()
        self.device = device
        self.s = torch.as_tensor(data["observations"], dtype=torch.float32, device=device)
        self.a = torch.as_tensor(data["actions"], dtype=torch.float32, device=device)
        self.r = torch.as_tensor(data["rewards"], dtype=torch.float32, device=device).view(-1, 1)
        self.ns = torch.as_tensor(data["next_observations"], dtype=torch.float32, device=device)
        self.done = torch.as_tensor(data["terminals"], dtype=torch.float32, device=device).view(-1, 1)
        self.n = self.s.shape[0]
        self.state_dim = self.s.shape[-1]
        self.action_dim = self.a.shape[-1]

    def sample(self, batch):
        idx = torch.randint(self.n, (batch,), device=self.device)
        return self.s[idx], self.a[idx], self.r[idx], self.ns[idx], self.done[idx]


class MLPActor(nn.Module):
    def __init__(self, sd, ad, h, max_action):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(sd, h), nn.ReLU(),
                                 nn.Linear(h, h), nn.ReLU(),
                                 nn.Linear(h, ad), nn.Tanh())
        self.max_action = max_action

    def forward(self, s):
        return self.max_action * self.net(s)


class QNetwork(nn.Module):
    """Deterministic Q MLP; stochasticity comes from ensemble members, not dropout."""
    def __init__(self, sd, ad, h):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(sd + ad, h), nn.ReLU(),
                                 nn.Linear(h, h), nn.ReLU(),
                                 nn.Linear(h, 1))

    def forward(self, s, a):
        return self.net(torch.cat([s, a], dim=-1))


class QEnsemble(nn.Module):
    def __init__(self, sd, ad, h, n):
        super().__init__()
        if n < 2:
            raise ValueError("--num-critics must be at least 2")
        self.members = nn.ModuleList([QNetwork(sd, ad, h) for _ in range(n)])

    def forward(self, s, a):
        return torch.stack([q(s, a) for q in self.members], dim=0)

    def stats(self, s, a):
        qs = self(s, a)
        return qs.mean(0), qs.std(0, unbiased=False)


class ValueNetwork(nn.Module):
    def __init__(self, sd, h):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(sd, h), nn.ReLU(),
                                 nn.Linear(h, h), nn.ReLU(),
                                 nn.Linear(h, 1))

    def forward(self, s):
        return self.net(s)


class CVAE(nn.Module):
    """Conditional VAE used by APAR's advantage-weighted behavior model."""
    def __init__(self, sd, ad, h, latent, max_action):
        super().__init__()
        self.max_action = max_action
        self.enc = nn.Sequential(nn.Linear(sd + ad, h), nn.ReLU(),
                                 nn.Linear(h, h), nn.ReLU())
        self.q_mu, self.q_logstd = nn.Linear(h, latent), nn.Linear(h, latent)
        self.prior = nn.Sequential(nn.Linear(sd, h), nn.ReLU(),
                                   nn.Linear(h, h), nn.ReLU())
        self.p_mu, self.p_logstd = nn.Linear(h, latent), nn.Linear(h, latent)
        self.dec = nn.Sequential(nn.Linear(sd + latent, h), nn.ReLU(),
                                 nn.Linear(h, h), nn.ReLU(),
                                 nn.Linear(h, ad), nn.Tanh())

    def forward(self, s, a):
        h = self.enc(torch.cat([s, a], -1))
        qm, qls = self.q_mu(h), self.q_logstd(h).clamp(-5, 2)
        ph = self.prior(s)
        pm, pls = self.p_mu(ph), self.p_logstd(ph).clamp(-5, 2)
        z = qm + torch.randn_like(qm) * qls.exp()
        recon = self.max_action * self.dec(torch.cat([s, z], -1))
        return recon, qm, qls, pm, pls

    def sample(self, s):
        ph = self.prior(s)
        pm, pls = self.p_mu(ph), self.p_logstd(ph).clamp(-5, 2)
        z = pm + torch.randn_like(pm) * pls.exp()
        return self.max_action * self.dec(torch.cat([s, z], -1))


def ensemble_statistics(target_q, s, a, inherent_noise_std):
    """Eq. (4) analogue: ensemble population std on target Q predictions."""
    target_q.eval()
    with torch.no_grad():
        mu, sigma = target_q.stats(s, a)
        if inherent_noise_std > 0:
            sigma = torch.sqrt(sigma.square() + inherent_noise_std ** 2)
    return mu, sigma


def adaptive_eta(sigma, eps_min, eps_max):
    eta = 2.0 * eps_max * (torch.sigmoid(sigma) - 0.5)
    return torch.clamp(torch.maximum(eta, torch.full_like(eta, eps_min)), max=eps_max)


def train_one(args, env_name, seed, raw_path, device):
    seed_all(seed)
    data = OfflineBuffer(env_name, device)
    sd, ad, h = data.state_dim, data.action_dim, args.hidden_dim
    actor = MLPActor(sd, ad, h, data.max_action).to(device)
    actor_targ = MLPActor(sd, ad, h, data.max_action).to(device)
    actor_targ.load_state_dict(actor.state_dict())
    qs = QEnsemble(sd, ad, h, args.num_critics).to(device)
    qt = QEnsemble(sd, ad, h, args.num_critics).to(device)
    qt.load_state_dict(qs.state_dict())
    value = ValueNetwork(sd, h).to(device)
    vae = CVAE(sd, ad, h, args.latent_dim or 2 * ad, data.max_action).to(device)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=args.actor_lr)
    q_opt = torch.optim.Adam(qs.parameters(), lr=args.critic_lr)
    v_opt = torch.optim.Adam(value.parameters(), lr=args.value_lr)
    vae_opt = torch.optim.Adam(vae.parameters(), lr=args.vae_lr)

    # Initial disagreement before the first gradient update.
    s0, a0, _, _, _ = data.sample(args.batch_size)
    _, sig0 = ensemble_statistics(qt, s0, a0, args.inherent_noise_std)
    rows = [{"dataset": env_name, "dataset_label": LABELS[env_name],
             "seed": seed, "step": 0, "sigma_q_mean": sig0.mean().item(),
             "sigma_q_within_batch_std": sig0.std(unbiased=False).item(),
             "critic_loss": float("nan"), "actor_loss": float("nan")}]
    interval = {k: [] for k in ("sigma", "sigma_batch", "critic", "actor")}
    start = time.time()

    for step in range(1, args.steps + 1):
        s, a, r, ns, done = data.sample(args.batch_size)
        # AWPL: advantage-weighted conditional VAE update.
        with torch.no_grad():
            adv = qs(s, a).mean(0) - value(s)
        recon, qm, qls, pm, pls = vae(s, a)
        weights = torch.exp((adv / args.aw_temperature).clamp(-20, 20)).clamp(max=args.weight_clip)
        recon_loss = ((recon - a) / max(data.max_action, 1e-6)).pow(2).sum(-1, keepdim=True)
        qvar, pvar = (2 * qls).exp(), (2 * pls).exp()
        kl = (pls - qls + (qvar + (qm - pm).pow(2)) / (2 * pvar) - 0.5).sum(-1, keepdim=True)
        vae_loss = (weights * recon_loss).mean() + kl.mean()
        vae_opt.zero_grad(set_to_none=True)
        vae_loss.backward()
        vae_opt.step()

        # Fig. 2 statistic is evaluated on the sampled dataset (s,a) pairs.
        with torch.no_grad():
            next_a = actor_targ(ns)
            mu_all, sig_all = ensemble_statistics(
                qt, torch.cat([s, ns]), torch.cat([a, next_a]), args.inherent_noise_std
            )
            b = s.shape[0]
            mu_s, sig_s = mu_all[:b], sig_all[:b]
            mu_ns, sig_ns = mu_all[b:], sig_all[b:]
            q_lcb_next = mu_ns - args.beta_lcb * sig_ns
            target = r + (1.0 - done) * args.gamma * q_lcb_next

        # Independent member updates; bootstrap masks are optional and explicit.
        q_opt.zero_grad(set_to_none=True)
        losses = []
        for q in qs.members:
            if args.bootstrap_ensemble:
                idx = torch.randint(b, (b,), device=device)
                pred, y = q(s[idx], a[idx]), target[idx]
            else:
                pred, y = q(s, a), target
            losses.append(F.mse_loss(pred, y))
        critic_loss = torch.stack(losses).mean()
        critic_loss.backward()
        q_opt.step()

        # APAR value regression.
        with torch.no_grad():
            q_data = qs(s, a).mean(0)
        value_loss = F.mse_loss(value(s), q_data)
        v_opt.zero_grad(set_to_none=True)
        value_loss.backward()
        v_opt.step()

        # AWPL action choice and UAR adaptive coefficient.
        with torch.no_grad():
            a_gen = vae.sample(s)
            v_s = value(s)
            adv_data = qs(s, a).mean(0) - v_s
            adv_gen = qs(s, a_gen).mean(0) - v_s
            a_bar = torch.where(adv_gen > adv_data, a_gen, a)
            eta = adaptive_eta(sig_s, args.epsilon_min, args.epsilon_max)

        freeze(qs, True)
        a_pi = actor(s)
        q_pi = qs(s, a_pi).mean(0)
        q_data_mean = qs(s, a).mean(0).mean().detach()
        denom = torch.where(q_data_mean.abs() < 1e-6,
                            torch.where(q_data_mean >= 0, 1e-6, -1e-6), q_data_mean)
        bc = (a_pi - a_bar).pow(2).sum(-1, keepdim=True)
        actor_loss = (eta * bc).mean() - q_pi.mean() / denom
        actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        actor_opt.step()
        freeze(qs, False)

        soft_update(actor, actor_targ, args.tau)
        soft_update(qs, qt, args.tau)

        interval["sigma"].append(sig_s.mean().item())
        interval["sigma_batch"].append(sig_s.std(unbiased=False).item())
        interval["critic"].append(critic_loss.item())
        interval["actor"].append(actor_loss.item())

        if step % args.log_interval == 0 or step == args.steps:
            rows.append({
                "dataset": env_name, "dataset_label": LABELS[env_name],
                "seed": seed, "step": step,
                "sigma_q_mean": float(np.mean(interval["sigma"])),
                "sigma_q_within_batch_std": float(np.mean(interval["sigma_batch"])),
                "critic_loss": float(np.mean(interval["critic"])),
                "actor_loss": float(np.mean(interval["actor"])),
            })
            print(f"[{env_name} seed={seed}] {step}/{args.steps} "
                  f"sigma_Q={rows[-1]['sigma_q_mean']:.6f} "
                  f"elapsed={(time.time()-start)/60:.1f} min", flush=True)
            interval = {k: [] for k in interval}

    exists = raw_path.exists()
    with raw_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        if not exists:
            writer.writeheader()
        writer.writerows(rows)
    del data, actor, actor_targ, qs, qt, value, vae
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def plot_results(raw_csv, out_dir, smooth_window):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    by_key = {}
    with raw_csv.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["dataset"], int(row["step"]))
            by_key.setdefault(key, {})[int(row["seed"])] = float(row["sigma_q_mean"])
    summary = []
    for ds in DATASETS:
        steps = sorted(k[1] for k in by_key if k[0] == ds)
        for step in steps:
            vals = np.asarray(list(by_key[(ds, step)].values()), dtype=float)
            summary.append({"dataset": ds, "dataset_label": LABELS[ds],
                            "step": step, "mean_sigma_q": vals.mean(),
                            "std_across_seeds": vals.std(ddof=1) if len(vals)>1 else 0.0,
                            "num_seeds": len(vals)})
    with (out_dir / "fig2_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=160)
    for ds in DATASETS:
        rs = [r for r in summary if r["dataset"] == ds]
        if not rs:
            continue
        x = np.asarray([r["step"] for r in rs], float)
        y = np.asarray([r["mean_sigma_q"] for r in rs], float)
        e = np.asarray([r["std_across_seeds"] for r in rs], float)
        if smooth_window > 1 and len(y) > 2:
            w = min(smooth_window, len(y))
            kernel = np.ones(w) / w
            y = np.convolve(np.pad(y, (w//2, w-1-w//2), mode="edge"), kernel, mode="valid")
            e = np.convolve(np.pad(e, (w//2, w-1-w//2), mode="edge"), kernel, mode="valid")
        ax.plot(x, y, label=LABELS[ds], linewidth=1.8)
        ax.fill_between(x, y-e, y+e, alpha=0.15)
    ax.set_xlabel("Training Steps")
    ax.set_ylabel(r"Standard Deviation of Q-value Estimates ($\sigma_Q$)")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.35)
    ax.legend(frameon=False)
    ax.set_title("APAR Fig. 2: Target-Q Ensemble Disagreement")
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_ensemble.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "fig2_ensemble.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig2_summary.csv, fig2_ensemble.png and fig2_ensemble.pdf")


def main():
    p = argparse.ArgumentParser(description="APAR Fig. 2 reproduction using Q ensemble")
    p.add_argument("--datasets", nargs="+", default=DATASETS)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--latent-dim", type=int, default=0)
    p.add_argument("--num-critics", type=int, default=5)
    p.add_argument("--bootstrap-ensemble", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--log-interval", type=int, default=1000)
    p.add_argument("--beta-lcb", type=float, default=0.1)
    p.add_argument("--aw-temperature", type=float, default=3.0)
    p.add_argument("--epsilon-min", type=float, default=0.1)
    p.add_argument("--epsilon-max", type=float, default=1.0)
    p.add_argument("--inherent-noise-std", type=float, default=0.0)
    p.add_argument("--weight-clip", type=float, default=1e6)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--actor-lr", type=float, default=3e-4)
    p.add_argument("--critic-lr", type=float, default=3e-4)
    p.add_argument("--value-lr", type=float, default=3e-4)
    p.add_argument("--vae-lr", type=float, default=3e-4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output-dir", default="outputs/apar_fig2_ensemble")
    p.add_argument("--smooth-window", type=int, default=5)
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args()
    if args.num_critics < 2 or args.steps < 1 or args.log_interval < 1:
        p.error("num-critics must be >=2; steps and log-interval must be positive")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw = out / "fig2_ensemble_raw.csv"
    if args.plot_only:
        plot_results(raw, out, args.smooth_window)
        return
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    with (out / "config.json").open("w", encoding="utf-8") as f:
        cfg = vars(args).copy()
        cfg["resolved_device"] = str(device)
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    if raw.exists():
        backup = raw.with_suffix(".previous.csv")
        raw.replace(backup)
        print(f"Previous raw log moved to {backup}")
    for ds in args.datasets:
        for seed in args.seeds:
            train_one(args, ds, seed, raw, device)
    plot_results(raw, out, args.smooth_window)


if __name__ == "__main__":
    main()
