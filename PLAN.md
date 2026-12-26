# Plan: get close to the Nash equilibrium

**Goal.** A player that a dedicated exploiter cannot beat by more than **0.05 game points per game**
(both seats, 95% CI). Today's best network loses by at least 0.23.
An exploiter gives a *lower* bound on the distance to Nash, so failing to beat us is evidence, not proof.

## Steps

| # | Step | Done when |
|---|---|---|
| 1 | **Game engine on the GPU** (`gpu_env.py`, PyTorch tensors, no Python loop over games) | Every field and legal move matches `snapszer_base.py` over 10,000+ random games |
| 2 | **Inputs with full memory**: who played what and when. The old inputs forget the order of play | Same features from the GPU engine and from a normal game state |
| 3 | **Self-play trainer on the GPU** (`train_nash.py`): policy gradient with a fixed pull towards mixed play that fades out. During training only, the critic sees all cards, which removes most of the luck | No CPU round trips inside a training step, checked by a test |
| 4 | **Prove the trainer finds equilibria** on small poker games where the exact answer is computable | Distance to Nash falls to near 0 there |
| 5 | **Exploiter** (`exploit.py`): train only to beat one frozen player | It finds the 0.23 we already know about in `snapszer_v7_search` |
| 6 | **Train on Snapszer** here on the CPU, then a full run on the RTX 4090 | Beats v7 and the search player; exploiter stays under 0.05 |
| 7 | Put the new player in the benchmark and the GUI | Playable |

## Self-check: past mistakes and what catches them

| Mistake we made before | Check | If it fails |
|---|---|---|
| Watched GPU % and games/s while nothing was learned | Every progress line shows playing strength against fixed opponents | Stop the run; do not tune speed |
| CPU was the bottleneck (GPU at ~10%) | Test fails on any CPU round trip in a step; the trainer prints time spent playing and learning | Fix the slow part before any long run |
| Trainer could not learn at all (CFR) | Step 4 before step 6, on games with a known answer | No long Snapszer run until it passes |
| Fast engine had different inputs or rules | Move-by-move comparison with the Python engine | Python engine is right; fix the fast one |
| Beating a weak opponent looked like success | Random is never used as a measure. Rule bot, v7, search player and an exploiter are | Strength claims need two of these |
| Small samples fooled us (−0.11 turned out to be −0.01) | Claims need 2,000+ fresh deals and a 95% CI | Run more deals before concluding |
| Training ran flat for hours | No gain over the last quarter of a run | Stop, change one thing, compare with a short run |
| "Converges to Nash" written but never tested | Only exploiter results may be described as distance to Nash | Reword or test |
| Documentation oversold | Numbers in docs come from a command that is written next to them | Remove the number |
