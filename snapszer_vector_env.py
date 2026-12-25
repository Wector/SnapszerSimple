import random

import numpy as np
import torch
from snapszer_base import SnapszerState, TOTAL_ACTIONS, OBSERVATION_SIZE


class SnapszerBatchedEnv:
    """
    A custom vector environment for Snapszer that handles batched opponent inference.
    Instead of simulating games sequentially, it advances all games in parallel.
    When opponents need to move, it collects all their observations and queries the GPU once.

    Player 0 always leads the first trick, so the learner's seat is drawn at random for
    every game. Otherwise it would never practise playing second.

    Deals and seats come from the global `random` module; seed that for a repeatable run.
    """
    def __init__(self, num_envs, device, opponent_policy_fn):
        self.num_envs = num_envs
        self.device = device
        self.opponent_policy_fn = opponent_policy_fn  # (obs_tensor, legal_actions_mask) -> action_tensor
        self.states = [None] * num_envs
        self.seats = [0] * num_envs  # which player the learner controls in each game

    def _new_game(self, i):
        self.states[i] = SnapszerState.new()  # no seed: the seeded shuffle is pure Python and very slow
        self.seats[i] = random.randrange(2)

    def reset(self):
        for i in range(self.num_envs):
            self._new_game(i)
        self._advance_to_turn()
        return self._get_obs(), self._get_infos()

    def step(self, actions):
        """Returns (obs, rewards, terminated, truncated, infos). Finished games restart
        immediately: their reward belongs to the finished game, their obs to the new one."""
        if isinstance(actions, torch.Tensor):
            actions = actions.cpu().numpy()
        # apply_action raises on an illegal move. That can only be a masking bug, so let it.
        for state, action in zip(self.states, actions):
            state.apply_action(int(action))
        self._advance_to_turn()

        rewards = np.zeros(self.num_envs, dtype=np.float32)
        terminated = np.zeros(self.num_envs, dtype=bool)
        for i, state in enumerate(self.states):
            if state.is_terminal():
                terminated[i] = True
                rewards[i] = state.returns()[self.seats[i]]
                self._new_game(i)
        # A new game needs opponent moves first when the learner plays second. A game cannot
        # end before the learner's first turn, so nothing can become terminal here.
        self._advance_to_turn()

        return self._get_obs(), rewards, terminated, np.zeros(self.num_envs, dtype=bool), self._get_infos()

    def _advance_to_turn(self):
        """Plays opponent moves, in batches, until every game is over or waiting for the learner."""
        while True:
            waiting = [s for s, seat in zip(self.states, self.seats)
                       if not s.is_terminal() and s.current_player != seat]
            if not waiting:
                return
            obs = np.array([s.observation_tensor(s.current_player) for s in waiting], dtype=np.float32)
            with torch.no_grad():
                actions = self.opponent_policy_fn(
                    torch.from_numpy(obs).to(self.device), self._legal_mask(waiting)).cpu().numpy()
            for state, action in zip(waiting, actions):
                state.apply_action(int(action))

    def _legal_mask(self, states):
        # Built on the CPU and sent once: writing single elements to a GPU tensor is very slow.
        mask = np.zeros((len(states), TOTAL_ACTIONS), dtype=bool)
        for i, s in enumerate(states):
            mask[i, s.legal_actions()] = True
        return torch.from_numpy(mask).to(self.device)

    def _get_obs(self):
        return np.array([s.observation_tensor(seat) for s, seat in zip(self.states, self.seats)],
                        dtype=np.float32).reshape(self.num_envs, OBSERVATION_SIZE)

    def _get_infos(self):
        return {"legal_actions_mask": self._legal_mask(self.states)}
