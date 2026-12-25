"""Run with: pytest test_ppo.py"""
import random
import sys

import numpy as np
import pytest
import torch

from benchmark import legal_mask, play_match, random_policy, rule_action, rule_policy
from ppo_agent import OWN_TRICKS_FEATURE, Agent, load_agent, save_agent
from snapszer_base import CLOSE_TALON_ACTION, EXCHANGE_TRUMP_ACTION, SnapszerState
from snapszer_vector_env import SnapszerBatchedEnv


@pytest.fixture(scope="module")
def train():
    argv, sys.argv = sys.argv, ["train_ppo_selfplay.py", "--device", "cpu", "--num-envs", "4", "--hidden-size", "16"]
    try:
        import train_ppo_selfplay
    finally:
        sys.argv = argv
    return train_ppo_selfplay


def random_states(n, seed=0):
    rng, out = random.Random(seed), []
    while len(out) < n:
        s = SnapszerState.new(rng.getrandbits(32))
        for _ in range(rng.randrange(14)):
            if not s.is_terminal():
                s.apply_action(rng.choice(s.legal_actions()))
        if not s.is_terminal():
            out.append(s)
    return out


def batch(states):
    obs = np.array([s.observation_tensor(s.current_player) for s in states], dtype=np.float32)
    return torch.from_numpy(obs), torch.from_numpy(legal_mask(states))


def random_opponent(obs, mask):
    return torch.multinomial(mask.float(), 1).squeeze(1)


# --- the four PPO bugs ---

def test_update_ratio_starts_at_one(train):
    """Before any gradient step, new and old log-probs must agree, forced closes included."""
    agent = Agent(16)
    obs, mask = batch(random_states(300))
    dist = agent.action_distribution(obs, mask)
    action, _ = train.explore_talon_close(dist, mask, 0.5)
    _, new_logprob, _, _ = agent.get_action_and_value(obs, mask, action)
    assert (action == CLOSE_TALON_ACTION).sum() > 10
    assert torch.allclose(new_logprob, dist.log_prob(action))
    assert (new_logprob > -50).all()  # an illegal move would be about -1e9


def test_forced_closes_are_weighted_back_to_the_policy(train):
    """Averaging with the weights must give the policy's own probabilities."""
    torch.manual_seed(0)
    state = next(s for s in random_states(2000)
                 if {CLOSE_TALON_ACTION, EXCHANGE_TRUMP_ACTION} <= set(s.legal_actions()))
    n = 200_000
    obs, mask = batch([state])
    dist = Agent(16).action_distribution(obs.expand(n, -1), mask.expand(n, -1))
    action, weight = train.explore_talon_close(dist, mask.expand(n, -1), 0.3)
    estimate = torch.zeros(22).index_add_(0, action, weight.detach()) / n
    assert (action == CLOSE_TALON_ACTION).float().mean() > dist.probs[0, CLOSE_TALON_ACTION] + 0.1
    assert torch.allclose(estimate, dist.probs[0], atol=0.01)


def test_no_forcing_changes_nothing(train):
    obs, mask = batch(random_states(300))
    dist = Agent(16).action_distribution(obs, mask)
    torch.manual_seed(0)
    plain = dist.sample()
    torch.manual_seed(0)
    action, weight = train.explore_talon_close(dist, mask, 0.0)
    assert torch.equal(action, plain)
    assert (weight == 1).all()


def test_observation_has_both_trick_counts():
    s = SnapszerState.new(0)
    s.tricks_won = [3, 1]
    assert s.observation_tensor(0)[70:72] == [0.3, 0.1]
    assert s.observation_tensor(1)[70:72] == [0.1, 0.3]


def test_learner_trains_from_both_seats():
    random.seed(1)
    env = SnapszerBatchedEnv(400, "cpu", random_opponent)
    obs, _ = env.reset()
    assert 140 < sum(env.seats) < 260
    for seat, o, s in zip(env.seats, obs, env.states):
        assert s.current_player == seat
        assert o[:20].sum() == len(s.hands[seat])
        assert (s.trick_cards[0] is None) == (seat == 0)  # the second seat faces a lead


# --- environment ---

def test_env_rewards_match_the_learners_seat():
    random.seed(2)
    env = SnapszerBatchedEnv(64, "cpu", random_opponent)
    _, infos = env.reset()
    finished = 0
    for _ in range(60):
        states, seats = list(env.states), list(env.seats)
        obs, rewards, terminated, truncated, infos = env.step(random_opponent(None, infos["legal_actions_mask"]))
        for i in range(64):
            assert terminated[i] == states[i].is_terminal()
            assert rewards[i] == (states[i].returns()[seats[i]] if terminated[i] else 0)
            assert env.states[i].current_player == env.seats[i]
        assert not truncated.any()
        assert (infos["legal_actions_mask"].numpy() == legal_mask(env.states)).all()
        finished += terminated.sum()
    assert finished > 100


# --- checkpoints ---

def test_checkpoint_round_trip(tmp_path):
    agent = Agent(16)
    save_agent(agent, tmp_path / "a.pt")
    loaded = load_agent(tmp_path / "a.pt")
    for a, b in zip(agent.parameters(), loaded.parameters()):
        assert torch.equal(a, b)


def test_old_checkpoint_plays_as_it_did_in_training(tmp_path):
    agent = Agent(16)
    torch.save(agent.state_dict(), tmp_path / "old.pt")
    obs, mask = batch(random_states(100))
    assert obs[:, OWN_TRICKS_FEATURE].any()
    as_trained = obs.clone()
    as_trained[:, OWN_TRICKS_FEATURE] = 0
    loaded = load_agent(tmp_path / "old.pt")
    assert torch.allclose(loaded.actor(obs), agent.actor(as_trained), atol=1e-6)
    assert torch.allclose(loaded.critic(obs), agent.critic(as_trained), atol=1e-6)


# --- benchmark ---

def test_rule_bot_is_legal_and_uses_no_hidden_information():
    rng = random.Random(0)
    for s in random_states(500):
        action = rule_action(s)
        assert action in s.legal_actions()
        # Reshuffle everything the player to move cannot see. The move must not change.
        opp = 1 - s.current_player
        hidden = s.hands[opp] + s.stock[s.stock_idx:]
        rng.shuffle(hidden)
        n = len(s.hands[opp])
        s.hands[opp], s.stock[s.stock_idx:] = sorted(hidden[:n]), hidden[n:]
        s.hand_masks[opp] = sum(1 << c for c in s.hands[opp])
        assert rule_action(s) == action


def test_match_is_fair_and_ranks_players():
    mirror = play_match(rule_policy, rule_policy, deals=300)
    assert mirror.game_points == 0  # deterministic bot, same deals, both seats: must cancel exactly
    strong = play_match(rule_policy, random_policy(random.Random(0)), deals=300)
    assert strong.game_points - strong.game_points_ci > 0.8
    weak = play_match(random_policy(random.Random(0)), rule_policy, deals=300)
    assert weak.game_points + weak.game_points_ci < -0.8
