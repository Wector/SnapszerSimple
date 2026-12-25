"""The PPO network and its checkpoint format, shared by training, benchmarking, the CLI and the GUI."""
import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical

from snapszer_base import OBSERVATION_SIZE, TOTAL_ACTIONS

# Bump whenever the meaning of an observation feature changes.
#   1: bare state_dict files. Feature 70 (own tricks won) was always 0.
#   2: feature 70 is filled in.
OBS_VERSION = 2
OWN_TRICKS_FEATURE = 70


class Agent(nn.Module):
    def __init__(self, hidden_size=1024):
        super().__init__()
        self.hidden_size = hidden_size
        self.critic = nn.Sequential(
            nn.Linear(OBSERVATION_SIZE, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )
        self.actor = nn.Sequential(
            nn.Linear(OBSERVATION_SIZE, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, TOTAL_ACTIONS),
        )

    def get_value(self, x):
        return self.critic(x)

    def action_distribution(self, x, legal_actions_mask):
        logits = self.actor(x).masked_fill(~legal_actions_mask.bool(), -1e9)
        return Categorical(logits=logits)

    def get_action_and_value(self, x, legal_actions_mask, action=None):
        """The mask is required: log-probs with and without it are not comparable."""
        probs = self.action_distribution(x, legal_actions_mask)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), probs.entropy(), self.critic(x)


def save_agent(agent, path):
    torch.save({"obs_version": OBS_VERSION, "hidden_size": agent.hidden_size, "model": agent.state_dict()}, path)


def load_agent(path, device="cpu"):
    """Load a checkpoint, old or new. The hidden size is read from the file."""
    data = torch.load(path, map_location=device, weights_only=True)
    if "model" in data:
        version, state_dict = data["obs_version"], data["model"]
    else:
        version, state_dict = 1, data
    if version > OBS_VERSION:
        raise ValueError(f"{path}: observation version {version} is newer than this code ({OBS_VERSION})")

    hidden_size, obs_size = state_dict["actor.0.weight"].shape
    if obs_size != OBSERVATION_SIZE:
        raise ValueError(f"{path}: trained on {obs_size} features, this code uses {OBSERVATION_SIZE}")
    if version < 2:
        # These weights never saw a non-zero input, so they are untrained noise.
        # Zeroing them makes the old agent play exactly as it did in training.
        for layer in ("actor.0.weight", "critic.0.weight"):
            state_dict[layer][:, OWN_TRICKS_FEATURE] = 0.0

    agent = Agent(hidden_size).to(device)
    agent.load_state_dict(state_dict)
    return agent
