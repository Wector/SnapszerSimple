import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import argparse
import json
import os
import random
import time

from benchmark import agent_policy, legal_mask, play_match, rule_policy
from ppo_agent import Agent, load_agent, save_agent
from snapszer_base import TOTAL_ACTIONS, OBSERVATION_SIZE, EXCHANGE_TRUMP_ACTION, CLOSE_TALON_ACTION
from snapszer_gym import SnapszerGymEnv
from snapszer_vector_env import SnapszerBatchedEnv

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-envs", type=int, default=1024, help="Number of parallel environments")
    parser.add_argument("--hidden-size", type=int, default=1024, help="Hidden layer size")
    parser.add_argument("--total-timesteps", type=int, default=10000000, help="Total timesteps")
    parser.add_argument("--benchmark", action="store_true", help="Run in benchmark mode (short duration)")
    parser.add_argument("--eval-freq", type=int, default=10, help="Evaluate every N updates")
    parser.add_argument("--exp-name", type=str, default="snapszer_ppo", help="Experiment name for saving models")
    parser.add_argument("--save-freq", type=int, default=50, help="Save model every N updates")
    parser.add_argument("--load-model", type=str, default="", help="Path to model checkpoint to load")
    parser.add_argument("--device", type=str, default="cuda", help="cuda, or cpu for small test runs")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (default: different every run)")
    parser.add_argument("--force-close-prob", type=float, default=0.0,
                        help="Chance of trying a talon close when it is legal; fades to 0 halfway through training")
    parser.add_argument("--minibatches", type=int, default=4, help="Gradient steps per pass over the data")
    args = parser.parse_args()
    return args

args = parse_args()

# --- STRICT GPU CHECK ---
if args.device.startswith("cuda") and not torch.cuda.is_available():
    raise RuntimeError("CRITICAL ERROR: GPU not detected! Training needs a CUDA-capable GPU (like your RTX 4090). "
                       "Use --device cpu only for small test runs. Aborting.")
device = torch.device(args.device)
if device.type == "cuda":
    print(f"GPU Detected: {torch.cuda.get_device_name(device)}")
# ------------------------

if args.seed is not None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

# Hyperparameters
LEARNING_RATE = 2.5e-4
NUM_STEPS = 128
NUM_ENVS = args.num_envs
TOTAL_TIMESTEPS = args.total_timesteps if not args.benchmark else NUM_ENVS * NUM_STEPS * 5 # 5 updates for benchmark
UPDATE_EPOCHS = 4
MINIBATCH_SIZE = (NUM_ENVS * NUM_STEPS) // args.minibatches # Auto-scale minibatch
GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_COEF = 0.2
ENT_COEF = 0.02
VF_COEF = 0.5
MAX_GRAD_NORM = 0.5

def opponent_policy_fn(obs_tensor, mask_tensor):
    """The opponent is the current agent itself (self-play)."""
    with torch.no_grad():
        return latest_agent.action_distribution(obs_tensor, mask_tensor).sample()


def explore_talon_close(dist, legal_masks, prob):
    """Sample moves, but with chance `prob` close the talon instead when that is legal.

    A trump exchange is left alone: we want to encourage that too.

    Returns (action, weight). The weight is pi(action) / (chance of playing it with forcing).
    The policy loss must be multiplied by it. Without it, forced closes count as if the agent
    kept choosing them, and one bad close after another drives that logit to -30 and
    damages the rest of the network.
    """
    action = dist.sample()
    prob = prob * legal_masks[:, CLOSE_TALON_ACTION].float()
    force = (action != EXCHANGE_TRUMP_ACTION) & (torch.rand_like(prob) < prob)
    action = torch.where(force, CLOSE_TALON_ACTION, action)

    pi_close, pi_exchange = dist.probs[:, CLOSE_TALON_ACTION], dist.probs[:, EXCHANGE_TRUMP_ACTION]
    close_weight = pi_close / (pi_close + prob * (1 - pi_close - pi_exchange)).clamp_min(1e-12)
    weight = torch.where(action == CLOSE_TALON_ACTION, close_weight,
                         torch.where(action == EXCHANGE_TRUMP_ACTION, 1.0, 1 / (1 - prob).clamp_min(1e-12)))
    return action, weight

class MetricsLogger:
    def __init__(self, log_path):
        self.log_path = log_path
        # Ensure directory exists
        os.makedirs(os.path.dirname(log_path), exist_ok=True)

    def log(self, metrics):
        with open(self.log_path, "a") as f:
            f.write(json.dumps(metrics) + "\n")

def evaluate_detailed(agent, update_step, num_games=100):
    """Plays a random opponent for detailed metrics, and the rule bot for the strength score.

    The agent leads the first trick in half of the games.
    """
    wins = 0
    draws = 0
    losses = 0
    
    # Detailed stats
    game_points_dist = {3: 0, 2: 0, 1: 0, 0: 0} # 0 for loss
    marriage_opportunities = 0
    marriage_declarations = 0
    
    # New metrics
    trump_exchanges = 0
    talon_closures = 0
    
    # Talon specific tracking
    games_with_talon_close = 0
    wins_with_talon_close = 0
    
    total_point_diff = 0
    
    # Create a separate env for evaluation
    def random_opp(obs, legal):
        return random.choice(legal)
        
    env = SnapszerGymEnv(opponent_policy=random_opp)
    
    for game in range(num_games):
        obs, info = env.reset(options={"controlled_player": game % 2})
        done = False
        talon_closed_in_this_game = False
        
        while not done:
            # Agent's turn
            # Check for marriage opportunity (Agent is leader, has K+Q)
            if env.state.can_declare_marriage(env.controlled_player):
                marriage_opportunities += 1
            
            is_responder = (env.state.leader != env.controlled_player)
            
            obs_tensor = torch.tensor(obs, dtype=torch.float32).to(device).unsqueeze(0)
            mask = torch.from_numpy(legal_mask([env.state])).to(device)
            
            with torch.no_grad():
                action, _, _, _ = agent.get_action_and_value(obs_tensor, mask)
                
            act_val = action.item()
            
            # Track special actions
            if act_val == EXCHANGE_TRUMP_ACTION:
                trump_exchanges += 1
            elif act_val == CLOSE_TALON_ACTION:
                talon_closures += 1
                talon_closed_in_this_game = True
            
            points_before = env.state.points[env.controlled_player]
            
            # Execute step
            obs, reward, terminated, truncated, info = env.step(act_val)
            done = terminated or truncated
            
            # Post-action checks
            points_after = env.state.points[env.controlled_player]
            
            # 1. Marriage Declaration Check
            if not is_responder:
                diff = points_after - points_before
                if diff == 20 or diff == 40:
                    marriage_declarations += 1
                            
            if done:
                # Calculate point difference
                p_agent = env.state.points[env.controlled_player]
                p_opp = env.state.points[1-env.controlled_player]
                total_point_diff += (p_agent - p_opp)

                if reward > 0:
                    wins += 1
                    gp = int(reward)
                    if gp in game_points_dist:
                        game_points_dist[gp] += 1
                    
                    if talon_closed_in_this_game:
                        wins_with_talon_close += 1
                        
                elif reward < 0:
                    losses += 1
                    game_points_dist[0] += 1
                else:
                    draws += 1
                
                if talon_closed_in_this_game:
                    games_with_talon_close += 1
                    
    win_rate = (wins / (wins + draws + losses)) * 100 if (wins + draws + losses) > 0 else 0
    
    vs_rule = play_match(agent_policy(agent, device), rule_policy, deals=500)

    metrics = {
        "update": update_step,
        "rule_game_points": vs_rule.game_points,
        "rule_game_points_ci": vs_rule.game_points_ci,
        "rule_win_rate": vs_rule.win_rate * 100,
        "win_rate": win_rate,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "gp_3": game_points_dist[3],
        "gp_2": game_points_dist[2],
        "gp_1": game_points_dist[1],
        "marriage_decl_rate": (marriage_declarations / marriage_opportunities) * 100 if marriage_opportunities > 0 else 0,
        "trump_exchange_rate": (trump_exchanges / num_games) * 100,
        "talon_close_rate": (talon_closures / num_games) * 100,
        "talon_close_count": talon_closures,
        "talon_close_win_rate": (wins_with_talon_close / games_with_talon_close) * 100 if games_with_talon_close > 0 else 0,
        "avg_point_diff": total_point_diff / num_games,
        "timestamp": time.time()
    }
    
    return metrics

def train():
    global latest_agent
    
    # Setup directories
    model_dir = os.path.join("models", args.exp_name)
    os.makedirs(model_dir, exist_ok=True)
    
    # Initialize Agent
    if args.load_model:
        print(f"Loading model from {args.load_model}...")
        agent = load_agent(args.load_model, device)
    else:
        agent = Agent(args.hidden_size).to(device)
        
    latest_agent = agent # Initialize immediately so opponent has a policy
    
    optimizer = optim.Adam(agent.parameters(), lr=LEARNING_RATE, eps=1e-5)
    
    # Initialize Batched Env
    # Note: SnapszerBatchedEnv takes (num_envs, device, policy_fn)
    envs = SnapszerBatchedEnv(NUM_ENVS, device, opponent_policy_fn)
    
    # Storage
    obs = torch.zeros((NUM_STEPS, NUM_ENVS, OBSERVATION_SIZE)).to(device)
    legal_masks = torch.zeros((NUM_STEPS, NUM_ENVS, TOTAL_ACTIONS), dtype=torch.bool).to(device)
    actions = torch.zeros((NUM_STEPS, NUM_ENVS), dtype=torch.long).to(device)
    logprobs = torch.zeros((NUM_STEPS, NUM_ENVS)).to(device)
    weights = torch.ones((NUM_STEPS, NUM_ENVS)).to(device)
    rewards = torch.zeros((NUM_STEPS, NUM_ENVS)).to(device)
    dones = torch.zeros((NUM_STEPS, NUM_ENVS)).to(device)
    values = torch.zeros((NUM_STEPS, NUM_ENVS)).to(device)
    
    # Starting state
    # SnapszerBatchedEnv returns (obs_np, infos)
    next_obs_np, infos = envs.reset()
    next_obs = torch.Tensor(next_obs_np).to(device)
    next_done = torch.zeros(NUM_ENVS).to(device)
    
    start_time = time.time()
    
    # Initialize Metrics Logger
    metrics_logger = MetricsLogger(os.path.join(model_dir, "metrics.jsonl"))

    print(f"Starting training loop on {device}...")
    print(f"{'Update':<8} | {'SPS':<8} | {'Win Rate (vs Rnd)':<18} | {'Pts/game (vs Rule)':<18} | {'Loss':<8}")
    print("-" * 72)
    
    num_updates = TOTAL_TIMESTEPS // (NUM_STEPS * NUM_ENVS)
    for update in range(1, num_updates + 1):
        latest_agent = agent 
        
        frac = 1.0 - (update - 1.0) / num_updates
        lrnow = frac * LEARNING_RATE
        optimizer.param_groups[0]["lr"] = lrnow
        # frac runs from 1 to 0, so this reaches 0 at the halfway point
        force_close_prob = args.force_close_prob * max(0.0, 2.0 * frac - 1.0)

        for step in range(0, NUM_STEPS):
            obs[step] = next_obs
            dones[step] = next_done
            
            # Get legal actions mask directly from infos (it's a tensor now!)
            current_masks = infos["legal_actions_mask"]
            legal_masks[step] = current_masks
            
            with torch.no_grad():
                dist = agent.action_distribution(next_obs, current_masks)
                action, weights[step] = explore_talon_close(dist, current_masks, force_close_prob)
                # Must be the log-prob of the move we really play, so take it after exploring
                logprob = dist.log_prob(action)
                value = agent.get_value(next_obs)
                values[step] = value.flatten()
            
            actions[step] = action
            logprobs[step] = logprob

            # Execute
            # envs.step takes tensor or numpy
            next_obs_np, reward, terminated, truncated, infos = envs.step(action)
            
            # reward is numpy array
            rewards[step] = torch.tensor(reward).to(device).view(-1)
            
            # done is numpy array
            done = np.logical_or(terminated, truncated)
            next_obs, next_done = torch.Tensor(next_obs_np).to(device), torch.Tensor(done).to(device)

        with torch.no_grad():
            next_value = agent.get_value(next_obs).reshape(1, -1)
            advantages = torch.zeros_like(rewards).to(device)
            lastgaelam = 0
            for t in reversed(range(NUM_STEPS)):
                if t == NUM_STEPS - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                delta = rewards[t] + GAMMA * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = delta + GAMMA * GAE_LAMBDA * nextnonterminal * lastgaelam
            returns = advantages + values

        # Flatten the batch
        b_obs = obs.reshape((-1, OBSERVATION_SIZE))
        b_logprobs = logprobs.reshape(-1)
        b_weights = weights.reshape(-1)
        b_actions = actions.reshape(-1)
        b_legal_masks = legal_masks.reshape((-1, TOTAL_ACTIONS))
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)

        b_inds = np.arange(NUM_STEPS * NUM_ENVS)
        clipfracs = []
        for epoch in range(UPDATE_EPOCHS):
            np.random.shuffle(b_inds)
            for start in range(0, NUM_STEPS * NUM_ENVS, MINIBATCH_SIZE):
                end = start + MINIBATCH_SIZE
                mb_inds = b_inds[start:end]

                _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                    b_obs[mb_inds], b_legal_masks[mb_inds], b_actions[mb_inds])
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs += [((ratio - 1.0).abs() > CLIP_COEF).float().mean().item()]

                mb_advantages = b_advantages[mb_inds]
                if True: 
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - CLIP_COEF, 1 + CLIP_COEF)
                pg_loss = (torch.max(pg_loss1, pg_loss2) * b_weights[mb_inds]).mean()

                newvalue = newvalue.view(-1)
                v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                v_clipped = b_values[mb_inds] + torch.clamp(
                    newvalue - b_values[mb_inds],
                    -CLIP_COEF,
                    CLIP_COEF,
                )
                v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                v_loss = 0.5 * v_loss_max.mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - ENT_COEF * entropy_loss + v_loss * VF_COEF

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), MAX_GRAD_NORM)
                optimizer.step()

        sps = int((NUM_STEPS * NUM_ENVS) / (time.time() - start_time))
        
        # Evaluation
        win_rate_str = rule_str = "-"
        if update % args.eval_freq == 0:
            metrics = evaluate_detailed(agent, update, num_games=100)
            metrics_logger.log(metrics)
            win_rate_str = f"{metrics['win_rate']:.1f}%"
            rule_str = f"{metrics['rule_game_points']:+.2f} ± {metrics['rule_game_points_ci']:.2f}"
            
        # Checkpointing
        if update % args.save_freq == 0:
            save_path = os.path.join(model_dir, f"agent_{update}.pt")
            latest_path = os.path.join(model_dir, "latest.pt")
            save_agent(agent, save_path)
            save_agent(agent, latest_path)
            # print(f"Model saved to {save_path}") # Optional: keep output clean
            
        print(f"{update:<8} | {sps:<8} | {win_rate_str:<18} | {rule_str:<18} | {loss.item():.4f}")
        start_time = time.time()

    # Final save
    final_path = os.path.join(model_dir, "final.pt")
    save_agent(agent, final_path)
    print(f"Final model saved to {final_path}")
    
    # envs.close() # BatchedEnv might not have close()
    print("Training complete.")

if __name__ == "__main__":
    train()
