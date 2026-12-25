"""Snapszer players that calculate their moves.

Both deal the cards they cannot see in many plausible ways, score every move in each deal,
and prefer the move with the best average game points. Once the talon is empty the
opponent's hand is known, so from there both play perfectly.

search_policy   solves each deal exactly, as if everybody saw all cards. Needs no network,
                but overrates plans that rely on seeing them, closing the talon above all.
rollout_policy  plays each deal out with a trained agent moving for both sides, each side
                seeing only its own cards. Improves on the agent it is given.

The solver plays by the rules in snapszer_base.py; test_search.py checks that they agree.
The one shortcut: whoever can exchange the trump jack always does.
"""
import copy

import numpy as np
from numba import int64, njit, prange

import torch

from snapszer_base import (
    CLOSE_MIN_ABOVE_TRUMP, CLOSE_TALON_ACTION, EXCHANGE_TRUMP_ACTION, NUM_CARDS, SnapszerState, TOTAL_ACTIONS,
)

# No cache=True on the functions below: numba 0.68 crashes when it loads functions that call
# each other from its disk cache. Compiling takes about 10 seconds per start instead.

POINTS = np.array([11, 10, 4, 3, 2] * 4, dtype=np.int64)
STOCK = 9  # face-down cards at the start; the face-up trump lies below them
ILLEGAL = -100.0
TT_BITS = 17
# Equal moves are common, above all when the game is decided. Then throw the cheapest card.
TIE_BREAK = np.append(-POINTS, [0, -20]) * 1e-6
_MULT = np.uint64(0x9E3779B97F4A7C15)


@njit(int64(int64), inline="always")
def low_bit(mask):
    """Index of the lowest set bit."""
    b = mask & -mask
    i = 0
    if b >= 1 << 10:
        b >>= 10
        i = 10
    while b > 1:
        b >>= 1
        i += 1
    return i


@njit(int64(int64), inline="always")
def bit_count(m):
    n = 0
    while m:
        m &= m - 1
        n += 1
    return n


@njit(int64(int64, int64, int64, int64))
def legal_replies(hand, lead, trump, strict):
    if not strict:
        return hand
    suit = lead // 5
    same = hand & (31 << (suit * 5))
    if same:
        better = same & ((1 << lead) - 1)  # ranks run from ace (lowest id) to jack
        return better if better else same
    trumps = hand & (31 << (trump * 5))
    return trumps if trumps else hand


@njit(int64(int64, int64), inline="always")
def win_value(loser_tricks, loser_points):
    """Game points for reaching 66."""
    return 3 if loser_tricks == 0 else (2 if loser_points < 33 else 1)


# In everything below, "me" is the player on lead. Values are game points for that player.
#   hm, ho  hands as bitmasks        pm, po  card points
#   tm, to  1 if that side has a trick
#   idx     cards drawn from stock   up      face-up trump card
#   closer  0 nobody, 1 me, 2 opponent


@njit
def solve(hm, ho, pm, po, tm, to, idx, up, closer, trump, stock, alpha, beta, keys, bounds):
    """Value of the position with me on lead (fail-soft alpha-beta)."""
    if False:
        return 0  # lets numba infer the return type of the recursion
    talon_open = closer == 0 and idx < STOCK
    jack = trump * 5 + 4
    if talon_open and (hm >> jack) & 1:
        hm = (hm ^ (1 << jack)) | (1 << up)
        up = jack

    key = np.uint64(
        hm | (ho << 20) | (pm << 40) | (po << 47) | (tm << 54) | (to << 55) | (closer << 56)
        | (idx << 58) | (int(up == jack) << 62)) + np.uint64(1)
    slot = np.int64((key * _MULT) >> np.uint64(40)) & (len(keys) - 1)
    if keys[slot] == key:
        lo, hi = bounds[slot, 0], bounds[slot, 1]
        if lo >= beta or lo == hi:
            return np.int64(lo)
        if hi <= alpha:
            return np.int64(hi)
        alpha, beta = max(alpha, lo), min(beta, hi)

    best, a = -9, alpha
    if talon_open and STOCK - idx >= CLOSE_MIN_ABOVE_TRUMP:
        best = solve(hm, ho, pm, po, tm, to, idx, up, 1, trump, stock, a, beta, keys, bounds)
        a = max(a, best)
    rest = hm
    while rest and best < beta:
        card = low_bit(rest)
        rest &= rest - 1
        v = lead_card(hm, ho, pm, po, tm, to, idx, up, closer, trump, card, stock, a, beta, keys, bounds)
        if v > best:
            best = v
            a = max(a, best)

    if keys[slot] != key:
        keys[slot] = key
        bounds[slot, 0], bounds[slot, 1] = -3, 3
    if best > alpha:
        bounds[slot, 0] = max(bounds[slot, 0], best)
    if best < beta:
        bounds[slot, 1] = min(bounds[slot, 1], best)
    return best


@njit
def lead_card(hm, ho, pm, po, tm, to, idx, up, closer, trump, card, stock, alpha, beta, keys, bounds):
    """Value for me of leading `card`: the opponent picks the worst reply for me."""
    strict = closer != 0 or idx >= STOCK
    rank = card % 5
    if not strict and (rank == 2 or rank == 3) and (hm >> (card + 5 - 2 * rank)) & 1:
        pm += 40 if card // 5 == trump else 20
        if pm >= 66:
            return win_value(to, po)
    hm ^= 1 << card
    best, b = 9, beta
    replies = legal_replies(ho, card, trump, strict)
    beats = 31 << (trump * 5) if card // 5 != trump else 0
    beats |= ((1 << card) - 1) & (31 << (card // 5 * 5))
    for group in (replies & beats, replies & ~beats):  # try to win the trick first
        while group and best > alpha:
            reply = low_bit(group)
            group &= group - 1
            v = play_trick(hm, ho, pm, po, tm, to, idx, up, closer, trump, card, reply,
                           stock, alpha, b, keys, bounds)
            if v < best:
                best = v
                b = min(b, best)
    return best


@njit
def play_trick(hm, ho, pm, po, tm, to, idx, up, closer, trump, card, reply, stock, alpha, beta, keys, bounds):
    """Value for me, who led `card` (already removed from hm), after `reply`."""
    ho ^= 1 << reply
    points = POINTS[card] + POINTS[reply]
    if card // 5 == reply // 5:
        i_win = card < reply
    else:
        i_win = reply // 5 != trump
    if i_win:
        pm, tm = pm + points, 1
        if pm >= 66:
            return win_value(to, po)
    else:
        po, to = po + points, 1
        if po >= 66:
            return -win_value(tm, pm)

    if closer == 0 and idx < STOCK:
        first = 1 << stock[idx]
        if idx + 1 < STOCK:
            second = 1 << stock[idx + 1]
            idx += 2
        else:
            second = 1 << up
            idx += 1
        if i_win:
            hm, ho = hm | first, ho | second
        else:
            hm, ho = hm | second, ho | first

    if hm == 0:
        if closer:  # nobody reached 66, so the closer has failed
            return -2 if closer == 1 else 2
        if i_win:
            return 3 if to == 0 else 1
        return -3 if tm == 0 else -1
    if i_win:
        return solve(hm, ho, pm, po, tm, to, idx, up, closer, trump, stock, alpha, beta, keys, bounds)
    return -solve(ho, hm, po, pm, to, tm, idx, up, 3 - closer if closer else 0, trump, stock,
                  -beta, -alpha, keys, bounds)


@njit
def action_values(v, opp_hand, stock, keys, bounds, out):
    """Exact value, for the player to move, of every legal action in one open-card world."""
    hand, pm, po, tm, to, idx, up, closer, trump, lead = v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9]
    keys[:] = 0
    if lead < 0:
        if closer == 0 and STOCK - idx >= CLOSE_MIN_ABOVE_TRUMP:
            out[CLOSE_TALON_ACTION] += solve(hand, opp_hand, pm, po, tm, to, idx, up, 1, trump, stock,
                                             -3, 3, keys, bounds)
        rest = hand
        while rest:
            card = low_bit(rest)
            rest &= rest - 1
            out[card] += lead_card(hand, opp_hand, pm, po, tm, to, idx, up, closer, trump, card, stock,
                                   -3, 3, keys, bounds)
    else:
        rest = legal_replies(hand, lead, trump, closer != 0 or idx >= STOCK)
        while rest:
            card = low_bit(rest)
            rest &= rest - 1
            # The opponent led, so solve from their side and flip.
            out[card] -= play_trick(opp_hand, hand, po, pm, to, tm, idx, up, 3 - closer if closer else 0,
                                    trump, lead, card, stock, -3, 3, keys, bounds)


@njit
def _next_random(state):
    state[0] ^= state[0] << np.uint64(13)
    state[0] ^= state[0] >> np.uint64(7)
    state[0] ^= state[0] << np.uint64(17)
    return state[0]


@njit
def _deal(v, rng, stock):
    """Deal the unseen cards at random. Returns the opponent's hand and fills the stock."""
    idx, known, possible, unseen, opp_size = v[5], v[10], v[11], v[12], v[13]
    cards = np.empty(NUM_CARDS, dtype=np.uint8)
    n = 0
    for pool in (possible, unseen & ~possible):  # only the first group can be in the hand
        start = n
        while pool:
            cards[n] = low_bit(pool)
            pool &= pool - 1
            n += 1
        for i in range(n - 1, start, -1):
            j = start + np.int64(_next_random(rng) % np.uint64(i - start + 1))
            cards[i], cards[j] = cards[j], cards[i]
        if start == 0:
            need = opp_size - bit_count(known)
            hand = known
            for i in range(need):
                hand |= 1 << cards[i]
    for i in range(need, n):
        if idx < STOCK:
            stock[idx] = cards[i]
            idx += 1
    return hand


@njit(parallel=True)
def _evaluate(views, seeds, worlds, out):
    for g in prange(len(views)):
        keys = np.empty(1 << TT_BITS, dtype=np.uint64)
        bounds = np.empty((1 << TT_BITS, 2), dtype=np.int8)
        stock = np.zeros(STOCK, dtype=np.uint8)
        rng = np.array([seeds[g]], dtype=np.uint64)
        v = views[g]
        # With an empty talon there is only one possible deal.
        n = 1 if v[7] == 0 and v[5] >= STOCK else worlds
        for _ in range(n):
            action_values(v, _deal(v, rng, stock), stock, keys, bounds, out[g])
        out[g] /= n


@njit(parallel=True)
def _solve_drawn(positions, out):
    """Value for the leader of positions with an empty, unclosed talon."""
    for g in prange(len(positions)):
        hm, ho, pm, po, tm, to, trump = positions[g]
        keys = np.zeros(1 << 10, dtype=np.uint64)
        bounds = np.empty((1 << 10, 2), dtype=np.int8)
        out[g] = solve(hm, ho, pm, po, tm, to, STOCK, trump * 5, 0, trump, np.zeros(STOCK, dtype=np.uint8),
                       -3, 3, keys, bounds)


def view(s):
    """Everything the player to move knows, as numbers. Hidden cards must never be read here."""
    me, opp = s.current_player, 1 - s.current_player
    lead = -1 if s.trick_cards[0] is None else s.trick_cards[0]
    lead_mask = 0 if lead < 0 else 1 << lead
    closer = 0 if s.closed_by is None else (1 if s.closed_by == me else 2)
    talon_drawn = s.talon_empty() and not s.closed

    unseen = ((1 << NUM_CARDS) - 1) & ~(s.hand_masks[me] | s.played_cards_mask | lead_mask)
    if not talon_drawn:
        unseen &= ~(1 << s.trump_card)  # it lies face up, also under a closed talon
    known = s.known_cards_mask[opp] & unseen
    unseen &= ~known
    possible = unseen & ~s.impossible_cards_mask[opp]
    return [s.hand_masks[me], s.points[me], s.points[opp], int(s.tricks_won[me] > 0), int(s.tricks_won[opp] > 0),
            s.stock_idx, s.trump_card, closer, s.trump, lead, known, possible, unseen, len(s.hands[opp])]


def compile_solver():
    """Compile now (10 to 15 seconds) rather than during the first moves."""
    _evaluate(np.array([view(SnapszerState.new(0))], dtype=np.int64), np.ones(1, dtype=np.uint64), 1,
              np.zeros((1, TOTAL_ACTIONS)))
    _solve_drawn(np.zeros((0, 7), dtype=np.int64), np.zeros(0, dtype=np.int64))
    _deal(np.array(view(SnapszerState.new(0)), dtype=np.int64), np.ones(1, dtype=np.uint64),
          np.zeros(STOCK, dtype=np.uint8))


def evaluate(states, worlds, seed=0):
    """Average game points of each action, shape (len(states), TOTAL_ACTIONS)."""
    out = np.zeros((len(states), TOTAL_ACTIONS))
    seeds = np.random.default_rng(seed).integers(1, 2**63, len(states)).astype(np.uint64)
    _evaluate(np.array([view(s) for s in states], dtype=np.int64), seeds, worlds, out)
    for row, s in zip(out, states):
        illegal = np.ones(TOTAL_ACTIONS, dtype=bool)
        illegal[s.legal_actions()] = False
        row[illegal] = ILLEGAL
    return out


def search_policy(worlds=30, seed=0):
    """A policy for benchmark.py: maps states to actions."""
    rng = np.random.default_rng(seed)

    def policy(states):
        values = evaluate(states, worlds, rng.integers(2**31))
        best = (values + TIE_BREAK).argmax(axis=1)
        return [EXCHANGE_TRUMP_ACTION if row[EXCHANGE_TRUMP_ACTION] > ILLEGAL else int(a)
                for row, a in zip(values, best)]

    return policy


def _in_drawn_endgame(s):
    return s.talon_empty() and not s.closed and s.trick_cards[0] is None


def _imagine(s, opp_hand, stock):
    """A copy of s in which the hidden cards are the given ones."""
    c = copy.copy(s)
    opp = 1 - s.current_player
    c.hands = [list(h) for h in s.hands]
    c.hands[opp] = [i for i in range(NUM_CARDS) if opp_hand >> i & 1]
    c.hand_masks = list(s.hand_masks)
    c.hand_masks[opp] = int(opp_hand)
    c.stock = [int(x) for x in stock]
    c.marriages_scored = [dict(m) for m in s.marriages_scored]
    for name in ("trick_cards", "points", "tricks_won", "known_cards_mask", "impossible_cards_mask"):
        setattr(c, name, list(getattr(s, name)))
    return c


def _play_out(games, agent_move):
    """Play all games to the end. Returns game points for player 0."""
    live = games
    while live:
        live = [g for g in live if not g.is_terminal() and not _in_drawn_endgame(g)]
        if live:
            for g, a in zip(live, agent_move(live)):
                g.apply_action(a)
    result = np.array([g.returns()[0] for g in games])
    drawn = [i for i, g in enumerate(games) if not g.is_terminal()]
    if drawn:
        rows = []
        for i in drawn:
            g, me = games[i], games[i].leader
            rows.append([g.hand_masks[me], g.hand_masks[1 - me], g.points[me], g.points[1 - me],
                         g.tricks_won[me] > 0, g.tricks_won[1 - me] > 0, g.trump])
        values = np.zeros(len(rows), dtype=np.int64)
        _solve_drawn(np.array(rows, dtype=np.int64), values)
        result[drawn] = [v if games[i].leader == 0 else -v for i, v in zip(drawn, values)]
    return result


def rollout_search(agent, worlds=30, device="cpu", seed=0):
    """Returns a function from states to (values, log_probs), both of shape (states, TOTAL_ACTIONS).

    values are the average game points of each action over `worlds` sampled deals, with
    `agent` moving for both sides after it; exact once the talon is empty; ILLEGAL where
    illegal; and 0 where only one action is legal. log_probs are the agent's own preferences.
    """
    # Imported here because benchmark.py builds these policies itself.
    from benchmark import agent_policy, legal_mask

    rng = np.random.default_rng(seed)
    agent_move = agent_policy(agent, device, seed)

    @torch.no_grad()
    def log_probs(states):
        obs = np.array([s.observation_tensor(s.current_player) for s in states], dtype=np.float32)
        dist = agent.action_distribution(
            torch.from_numpy(obs).to(device), torch.from_numpy(legal_mask(states)).to(device))
        return dist.logits.cpu().numpy()

    def search(states):
        values = np.where(legal_mask(states), 0.0, ILLEGAL)
        solvable = [i for i, s in enumerate(states) if s.talon_empty() and not s.closed]
        if solvable:
            values[solvable] = evaluate([states[i] for i in solvable], worlds=1)

        games, owner = [], []
        for i, s in enumerate(states):
            legal = s.legal_actions()
            if len(legal) == 1 or (s.talon_empty() and not s.closed):
                continue
            v = np.array(view(s), dtype=np.int64)
            xorshift = np.array([rng.integers(1, 2**63)], dtype=np.uint64)
            stock = np.array(s.stock, dtype=np.uint8)
            for _ in range(worlds):
                hand = _deal(v, xorshift, stock)
                for a in legal:  # every move is tried in the same deals
                    g = _imagine(s, hand, stock)
                    g.apply_action(a)
                    games.append(g)
                    owner.append((i, a, 1 if s.current_player == 0 else -1))
        if games:
            row, action, sign = np.array(owner).T
            np.add.at(values, (row, action), sign * _play_out(games, agent_move) / worlds)
        return values, log_probs(states)

    return search


def rollout_policy(agent, worlds=30, prior=0.1, device="cpu", seed=0):
    """Play each move out in `worlds` sampled deals, with `agent` moving for both sides.

    `prior` is how much we trust the agent's own preference, in game points per factor e of
    probability. It keeps sampling noise from overruling the agent on close calls.
    """
    search = rollout_search(agent, worlds, device, seed)

    def policy(states):
        values, log_probs = search(states)
        exact = np.array([s.talon_empty() and not s.closed for s in states])
        score = values + np.where(exact[:, None], TIE_BREAK, prior * np.maximum(log_probs, -100))
        return score.argmax(axis=1).tolist()

    return policy
