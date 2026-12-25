"""Improve a network with the search player built on it (search_agent.rollout_policy).

Each iteration:
  1. The search player plays itself. For every position it records how many game points
     each legal move was worth.
  2. The network moves towards the better moves.
  3. The new network drives the search in the next iteration.

    python train_from_search.py --model models/snapszer_v7_search/final.pt --exp-name snapszer_v8_search

models/snapszer_v7_search was trained this way from snapszer_v6_forced_hard, with
--iterations 12 --games 19200.

Playing runs on all CPU cores; the GPU, if there is one, only does step 2. The critic is
not trained, because neither the search nor the benchmark uses it.
"""
import argparse
import copy
import json
import multiprocessing
import os
import time

import numpy as np
import torch

from benchmark import agent_policy, legal_mask, play_match, rule_policy
from ppo_agent import load_agent, save_agent
from snapszer_base import SnapszerState

GAMES_PER_TASK = 64


def _init_worker():
    """One thread per process: the processes already use every core."""
    import numba
    import search_agent
    numba.set_num_threads(1)
    torch.set_num_threads(1)
    search_agent.compile_solver()


def play_games(task):
    """Play GAMES_PER_TASK search games. Returns observations, legal masks and move values."""
    from search_agent import rollout_search

    path, worlds, temperature, seed = task
    search = rollout_search(load_agent(path).eval(), worlds, seed=seed)
    rng = np.random.default_rng(seed)
    games = [SnapszerState.new() for _ in range(GAMES_PER_TASK)]
    observations, masks, all_values = [], [], []
    while games:
        mask = legal_mask(games)
        values, log_probs = search(games)
        decisions = mask.sum(axis=1) > 1
        observations += [s.observation_tensor(s.current_player) for s, d in zip(games, decisions) if d]
        masks.append(mask[decisions])
        all_values.append(values[decisions])

        # Mostly the best move, sometimes a close second, so that games differ.
        gumbel = rng.gumbel(size=values.shape)
        score = np.where(mask, values / temperature + np.maximum(log_probs, -10) + gumbel, -np.inf)
        for s, a in zip(games, score.argmax(axis=1)):
            s.apply_action(int(a))
        games = [s for s in games if not s.is_terminal()]
    return np.array(observations, dtype=np.float32), np.concatenate(masks), np.concatenate(all_values).astype(np.float32)


def improve(agent, data, epochs, batch_size, learning_rate, temperature, entropy_bonus, device):
    """Maximise the average value of the moves chosen, minus temperature * KL(new || old).

    The values are noisy. The objective is linear in them, so their noise averages out over
    similar positions; copying the best move of each search instead would learn the noise.
    """
    old = copy.deepcopy(agent)
    obs, mask, values = (torch.from_numpy(x).to(device) for x in data)
    values = values.masked_fill(~mask, 0.0)
    values = values - values.sum(1, keepdim=True) / mask.sum(1, keepdim=True)
    optimizer = torch.optim.Adam(agent.actor.parameters(), lr=learning_rate)
    steps = epochs * (len(obs) // batch_size)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda i: 1 - i / steps)
    gains = []
    for _ in range(epochs):
        order = torch.randperm(len(obs), device=device)
        for i in range(len(obs) // batch_size):
            b = order[i * batch_size:(i + 1) * batch_size]
            with torch.no_grad():
                old_log_p = old.action_distribution(obs[b], mask[b]).logits.clamp(min=-10)
            log_p = agent.action_distribution(obs[b], mask[b]).logits.masked_fill(~mask[b], 0.0)
            p = log_p.exp() * mask[b]
            old_log_p = old_log_p.masked_fill(~mask[b], 0.0)
            gain = (p * values[b]).sum(1)
            kl = (p * (log_p - old_log_p)).sum(1)
            entropy = -(p * log_p).sum(1)
            loss = -(gain - temperature * kl + entropy_bonus * entropy).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.actor.parameters(), 0.5)
            optimizer.step()
            schedule.step()
            old_gain = (old_log_p.exp() * mask[b] * values[b]).sum(1)
            gains.append(((gain - old_gain).mean().item(), kl.mean().item(), entropy.mean().item()))
    return np.mean(gains[-(len(obs) // batch_size):], axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="checkpoint to start from")
    parser.add_argument("--exp-name", required=True, help="results go to models/EXP_NAME")
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--games", type=int, default=20000, help="search games per iteration")
    parser.add_argument("--worlds", type=int, default=3, help="sampled deals per move while playing; few deals and many games learn faster")
    parser.add_argument("--keep", type=int, default=3, help="train on the games of this many iterations")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--temperature", type=float, default=0.03, help="higher = smaller steps per iteration")
    parser.add_argument("--entropy", type=float, default=0.01, help="keeps the play mixed, hence hard to read")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="for step 2")
    parser.add_argument("--eval-deals", type=int, default=2000)
    args = parser.parse_args()

    out_dir = os.path.join("models", args.exp_name)
    os.makedirs(out_dir)  # fails rather than overwriting an earlier run
    agent = load_agent(args.model, args.device)
    start = agent_policy(load_agent(args.model, args.device), args.device)
    latest = os.path.join(out_dir, "latest.pt")
    save_agent(agent, latest)
    history = []

    print(f"Starting {args.workers} players...")
    with multiprocessing.get_context("spawn").Pool(args.workers, _init_worker) as pool:
        for iteration in range(1, args.iterations + 1):
            t0 = time.time()
            seeds = np.random.SeedSequence().generate_state(-(-args.games // GAMES_PER_TASK))
            tasks = [(latest, args.worlds, args.temperature, int(s)) for s in seeds]
            parts = list(pool.imap_unordered(play_games, tasks))
            history = (history + [[np.concatenate(x) for x in zip(*parts)]])[-args.keep:]
            t1 = time.time()
            gain, kl, entropy = improve(agent, [np.concatenate(x) for x in zip(*history)], args.epochs,
                                        args.batch_size, args.learning_rate, args.temperature, args.entropy, args.device)
            save_agent(agent, latest)
            save_agent(agent, os.path.join(out_dir, f"iter_{iteration}.pt"))
            t2 = time.time()

            row = {"iteration": iteration, "positions": len(history[-1][0]), "gain": gain, "kl": kl, "entropy": entropy}
            for name, opponent in (("start", start), ("rule", rule_policy)):
                r = play_match(agent_policy(agent, args.device), opponent, args.eval_deals)
                row[name] = r.game_points
                row[name + "_ci"] = r.game_points_ci
            row.update(play_s=t1 - t0, train_s=t2 - t1, eval_s=time.time() - t2)
            with open(os.path.join(out_dir, "search_training.jsonl"), "a") as f:
                f.write(json.dumps({k: float(v) for k, v in row.items()}) + "\n")
            print(f"{iteration:3d}  {row['positions']} positions  network alone: vs start {row['start']:+.3f} "
                  f"± {row['start_ci']:.3f}, vs rule {row['rule']:+.3f} ± {row['rule_ci']:.3f}  "
                  f"(kl {kl:.3f}, entropy {entropy:.3f}; {row['play_s']:.0f}+{row['train_s']:.0f}+{row['eval_s']:.0f} s)",
                  flush=True)
    os.replace(latest, os.path.join(out_dir, "final.pt"))


if __name__ == "__main__":
    main()
