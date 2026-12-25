"""Run with: pytest test_search.py"""
import copy
import random

import numpy as np

import search_agent
from benchmark import play_match, random_policy
from ppo_agent import Agent
from search_agent import STOCK, action_values, evaluate, rollout_policy, search_policy, view
from snapszer_base import EXCHANGE_TRUMP_ACTION, NUM_CARDS, SnapszerState


def minimax(s, alpha=-3, beta=3):
    """Slow, obvious reference on the real engine. Value for player 0."""
    if s.is_terminal():
        return s.returns()[0]
    legal = s.legal_actions()
    if EXCHANGE_TRUMP_ACTION in legal:
        legal = [EXCHANGE_TRUMP_ACTION]  # the solver's one shortcut
    maximize = s.current_player == 0
    best = -9 if maximize else 9
    for a in legal:
        child = clone(s)
        child.apply_action(a)
        v = minimax(child, alpha, beta)
        if maximize:
            best = max(best, v)
            alpha = max(alpha, best)
        else:
            best = min(best, v)
            beta = min(beta, best)
        if alpha >= beta:
            break
    return best


def clone(s):
    c = copy.copy(s)
    for name in ("hands", "marriages_scored"):
        setattr(c, name, [copy.copy(x) for x in getattr(s, name)])
    for name in ("hand_masks", "trick_cards", "points", "tricks_won", "known_cards_mask", "impossible_cards_mask"):
        setattr(c, name, list(getattr(s, name)))
    return c


def positions(n, seed, accept):
    rng, out = random.Random(seed), []
    while len(out) < n:
        s = SnapszerState.new(rng.getrandbits(32))
        while not s.is_terminal() and len(out) < n:
            if accept(s) and rng.random() < 0.5:
                out.append(clone(s))
            s.apply_action(rng.choice(s.legal_actions()))
    return out


def open_card_values(s):
    """The solver's values in the real deal, hidden cards included."""
    out = np.zeros(22)
    keys = np.zeros(1 << search_agent.TT_BITS, dtype=np.uint64)
    bounds = np.zeros((1 << search_agent.TT_BITS, 2), dtype=np.int8)
    stock = np.array(s.stock, dtype=np.uint8)
    action_values(np.array(view(s), dtype=np.int64), s.hand_masks[1 - s.current_player], stock, keys, bounds, out)
    return out


def check_against_minimax(states):
    for s in states:
        got = open_card_values(s)
        sign = 1 if s.current_player == 0 else -1
        for a in s.legal_actions():
            child = clone(s)
            child.apply_action(a)
            assert got[a] == sign * minimax(child), (s.public_str(), s.hands, a)


def no_exchange(s):
    return EXCHANGE_TRUMP_ACTION not in s.legal_actions()  # the player just exchanges


def test_solver_matches_the_rules_with_open_talon():
    check_against_minimax(positions(120, 0, lambda s: not s.strict_rules_active() and STOCK - s.stock_idx <= 3
                                    and no_exchange(s)))


def test_solver_matches_the_rules_with_closed_or_empty_talon():
    check_against_minimax(positions(400, 1, lambda s: s.closed))
    check_against_minimax(positions(300, 2, lambda s: s.strict_rules_active() and not s.closed))


def reshuffle_hidden(s, rng):
    """The same position with every card the player to move cannot know dealt again."""
    opp = 1 - s.current_player
    known, possible, unseen, size = view(s)[10:]
    assert (known | possible) & s.hand_masks[opp] == s.hand_masks[opp]  # the truth is never ruled out
    pool = [c for c in range(NUM_CARDS) if possible >> c & 1]
    fixed = [c for c in range(NUM_CARDS) if known >> c & 1]
    rng.shuffle(pool)
    t = clone(s)
    t.hands[opp] = sorted(fixed + pool[:size - len(fixed)])
    t.hand_masks[opp] = sum(1 << c for c in t.hands[opp])
    rest = [c for c in range(NUM_CARDS) if unseen >> c & 1 and c not in t.hands[opp]]
    rng.shuffle(rest)
    t.stock = s.stock[:s.stock_idx] + rest[:STOCK - s.stock_idx]
    t.deck = None
    return t


def test_no_hidden_information():
    rng = random.Random(0)
    for s in positions(150, 3, lambda s: sum(s.tricks_won) >= 2):
        assert np.array_equal(evaluate([s], 3, seed=7), evaluate([reshuffle_hidden(s, rng)], 3, seed=7))


def test_rollouts_use_no_hidden_information_and_leave_the_state_alone():
    rng, agent = random.Random(0), Agent(16)
    states = positions(80, 5, lambda s: True)
    before = [clone(s) for s in states]
    moves = rollout_policy(agent, worlds=4, seed=1)(states)
    assert states == before
    assert all(a in s.legal_actions() for a, s in zip(moves, states))
    assert moves == rollout_policy(agent, worlds=4, seed=1)([reshuffle_hidden(s, rng) for s in states])


def test_rollout_result_is_a_real_game_result():
    """Playing out must agree with finishing the game on the real engine, endgame solver included."""
    def first_legal(states):
        return [s.legal_actions()[-1] for s in states]

    for s in positions(200, 6, lambda s: True):
        got = search_agent._play_out([clone(s)], first_legal)[0]
        while not s.is_terminal() and not search_agent._in_drawn_endgame(s):
            s.apply_action(first_legal([s])[0])
        assert got == minimax(s)


def test_dealt_worlds_are_possible():
    for s in positions(300, 4, lambda s: True):
        v = np.array(view(s), dtype=np.int64)
        stock = np.zeros(STOCK, dtype=np.uint8)
        rng = np.array([12345], dtype=np.uint64)
        for _ in range(5):
            hand = search_agent._deal(v, rng, stock)
            known, possible, unseen, size = v[10:]
            assert bin(hand).count("1") == size
            assert hand & known == known and hand & ~(known | possible) == 0
            if s.stock_idx < STOCK:
                left = sum(1 << int(c) for c in stock[s.stock_idx:])
                assert left | hand == unseen | known and left & hand == 0


def test_beats_random_clearly():
    """A smoke test. Measure real strength with benchmark.py, which needs far more deals."""
    r = play_match(search_policy(worlds=3), random_policy(random.Random(0)), deals=40)
    assert r.game_points - r.game_points_ci > 0.8
