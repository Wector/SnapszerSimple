"""Measure how strong an agent is.

    python benchmark.py models/snapszer_v6_forced_hard/final.pt
    python benchmark.py NEW.pt --opponents rule models/snapszer_v6_forced_hard/final.pt --deals 5000

Search players (search_agent.py) are named search[DEALS][:CHECKPOINT]:
    search30           30 sampled deals per move, no network
    search30:FINAL.pt  30 sampled deals per move, played out by that agent
They are slow, so use fewer --deals, for example 200.

Every deal is played twice with the seats swapped, so neither the cards nor the
opening lead favour one side. Game points per game is the number to optimise: it is what
the game is scored on, and it has far more headroom than the win rate against random.
"""
import argparse
import copy
import math
import os
import random
from dataclasses import dataclass

import numpy as np
import torch

from ppo_agent import load_agent
from snapszer_base import (
    EXCHANGE_TRUMP_ACTION, NUM_CARDS, TOTAL_ACTIONS, SnapszerState,
    card_points, cid_rank, cid_suit, trick_winner,
)

# A policy maps a list of states (each with its own player to move) to a list of actions.


def random_policy(rng):
    return lambda states: [rng.choice(s.legal_actions()) for s in states]


def rule_action(s):
    """A fixed, simple club player. Uses only its own hand and public information.

    Do not tune this: it is a yardstick, and changing it makes old results incomparable.
    """
    legal = s.legal_actions()
    if EXCHANGE_TRUMP_ACTION in legal:
        return EXCHANGE_TRUMP_ACTION
    me, trump = s.current_player, s.trump
    cards = [a for a in legal if a < NUM_CARDS]

    def cost(c):  # how much we mind losing this card
        return card_points(c) + (12 if cid_suit(c) == trump else 0)

    lead = s.trick_cards[0]
    if lead is None:
        if s.strict_rules_active():
            return max(cards, key=lambda c: (cid_suit(c) == trump, card_points(c)))
        marriages = [
            c for c in cards
            if cid_rank(c) in (2, 3)
            and not s.marriages_scored[me][cid_suit(c)]
            and (c + 1 if cid_rank(c) == 2 else c - 1) in cards
        ]
        if marriages:
            return max(marriages, key=lambda c: (cid_suit(c) == trump, c))
        return min(cards, key=cost)

    winning = [c for c in cards if trick_winner(lead, c, trump, False) == 1]
    plain = [c for c in winning if cid_suit(c) != trump]
    if plain:
        return max(plain, key=card_points)
    if winning and (card_points(lead) >= 10 or s.strict_rules_active()):
        return min(winning, key=cost)
    return min(cards, key=cost)


def rule_policy(states):
    return [rule_action(s) for s in states]


def legal_mask(states):
    mask = np.zeros((len(states), TOTAL_ACTIONS), dtype=bool)
    for i, s in enumerate(states):
        mask[i, s.legal_actions()] = True
    return mask


def agent_policy(agent, device="cpu", seed=None):
    """Samples from the agent's mixed strategy, as in training."""
    generator = None if seed is None else torch.Generator(device=device).manual_seed(seed)

    @torch.no_grad()
    def policy(states):
        obs = np.array([s.observation_tensor(s.current_player) for s in states], dtype=np.float32)
        dist = agent.action_distribution(
            torch.from_numpy(obs).to(device), torch.from_numpy(legal_mask(states)).to(device))
        return torch.multinomial(dist.probs, 1, generator=generator).squeeze(1).tolist()

    return policy


@dataclass
class Result:
    games: int
    win_rate: float        # both seats
    win_rate_leading: float
    win_rate_second: float
    game_points: float     # average game points per game, positive = stronger than the opponent
    game_points_ci: float  # 95% half-width


def play_match(policy, opponent, deals, seed=0):
    """Play `deals` deals twice each, with seats swapped."""
    fresh = [SnapszerState.new(seed + i) for i in range(deals)]
    games = [(s, 0) for s in fresh] + [(copy.deepcopy(s), 1) for s in fresh]  # (state, our seat)

    live = games
    while live:
        ours = [s for s, seat in live if s.current_player == seat]
        theirs = [s for s, seat in live if s.current_player != seat]
        for side, states in ((policy, ours), (opponent, theirs)):
            if states:
                for s, a in zip(states, side(states)):
                    s.apply_action(a)
        live = [g for g in live if not g[0].is_terminal()]

    points = np.array([s.returns()[seat] for s, seat in games]).reshape(2, deals)
    per_deal = points.mean(axis=0)  # the two games of a deal are not independent
    ci = 1.96 * per_deal.std(ddof=1) / math.sqrt(deals) if deals > 1 else math.inf
    leading, second = (points > 0).mean(axis=1)
    return Result(2 * deals, float((leading + second) / 2), float(leading), float(second),
                  float(per_deal.mean()), float(ci))


def make_policy(name, device, seed):
    if name == "random":
        return random_policy(random.Random(seed))
    if name == "rule":
        return rule_policy
    if name.startswith("search"):
        # Imported only when needed: compiling the solver takes about 10 seconds.
        from search_agent import rollout_policy, search_policy
        kind, _, path = name.partition(":")
        worlds = int(kind[len("search"):] or 30)
        if path:
            return rollout_policy(load_agent(path, device), worlds, device=device, seed=seed)
        return search_policy(worlds, seed)
    return agent_policy(load_agent(name, device), device, seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("agents", nargs="+", help="checkpoint paths, 'rule', 'random', or a search player (see above)")
    parser.add_argument("--opponents", nargs="+", default=["random", "rule"], help="same choices as agents")
    parser.add_argument("--deals", type=int, default=2000, help="deals per match; each is played from both seats")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    def label(name):
        prefix, _, path = name.rpartition(":") if name.startswith("search") else ("", "", name)
        return (prefix + ":" if prefix else "") + os.sep.join(os.path.normpath(path).split(os.sep)[-2:])

    width = max(len(label(n)) for n in args.agents + args.opponents)
    print(f"{'agent':<{width}}  {'opponent':<{width}}  {'game pts/game':>15}  {'win':>6}  {'leading':>7}  {'second':>6}")
    for a in args.agents:
        for o in args.opponents:
            r = play_match(make_policy(a, args.device, args.seed + 1), make_policy(o, args.device, args.seed + 2),
                           args.deals, args.seed)
            print(f"{label(a):<{width}}  {label(o):<{width}}  {r.game_points:>+7.3f} ± {r.game_points_ci:.3f}"
                  f"  {r.win_rate:>6.1%}  {r.win_rate_leading:>7.1%}  {r.win_rate_second:>6.1%}", flush=True)


if __name__ == "__main__":
    main()
