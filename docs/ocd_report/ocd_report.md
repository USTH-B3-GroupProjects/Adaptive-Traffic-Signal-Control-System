# Adaptive Traffic Signal Control on the O Cho Dua Map: Fixed-Time, Rule-Based and DQN

Stage 1 report for the O Cho Dua map; same structure and protocol as the Map_Nga_Tu report (`docs/baseline_report/baseline_report.md`). All DQN training and all evaluation on this map use SUMO 1.28.0.

## 1. Summary

Results for 3 DRL seeds (0, 1, 2) are in for all four scenarios. Facts (SUMO 1.28.0):

1. On this map the rule-based controller of the team is **worse than the fixed-time program in all four scenarios** (mean queue +1% to +12%, mean total waiting time +10% to +26%). So the bar for DQN is the fixed-time program.
2. The constant policy "always SWITCH" (change to the next green phase as soon as the 30 s minimum green allows) is also worse than fixed-time in all four scenarios (mean queue +7.5% to +10.1%, mean total waiting time +17.1% to +24.8%; Section 3.4). Compared with the rule-based controller it is slightly worse in Low and Medium, about equal in Imbalance and slightly better in High.
3. DQN (3 DRL seeds per scenario; best validation checkpoint; mean ± SD over DRL seeds; Sections 3.2, 3.3, 3.5): **DQN does not beat the fixed-time program in any scenario.** Its mean total waiting time is 11% to 25% higher than fixed-time in all four scenarios, and its mean queue is 4% to 10% higher in Low, Medium and Imbalance and equal in High (−0.3%). Relative to the rule-based controller, DQN is about equal in Low and Imbalance (differences of the order of the standard deviations or smaller), worse in Medium (−3.6% queue, −8.0% wait) and better in High (+10.5% queue, +6.0% wait).
4. Many trained models collapse to the constant policy "always SWITCH": 3 of 12 best checkpoints (all three in Medium) and 4 of 12 final models (Medium seeds 0 and 2, High seed 0, Imbalance seed 0) give exactly the always-SWITCH numbers (Section 3.5). In Medium DQN never learned anything beyond the constant policy in the best-checkpoint results.

5. The minimum green explains much of the gap to fixed-time. With the 30 s minimum and 5 s decisions the shortest cycle is about 160 s, against 149 s for the fixed-time program. With a shorter minimum green the constant policy "always SWITCH" gets better and passes fixed-time: with 25 s (cycle about 140 s) it is better in Low and for the waiting time in High and about equal in Medium and Imbalance; with 20 s (cycle about 120 s) it is better than fixed-time in all four scenarios (mean queue 6.0% to 20.7% lower, mean total waiting time 20.2% to 38.2% lower; Section 3.7). DQN and the rule-based controller were re-run with the 20 s minimum green for High and Imbalance only (item 6).
6. With a 20 s minimum green (extra experiment, High and Imbalance only, one DRL seed, DQN trained with `--tag mg20`; Section 3.8) **DQN beats the fixed-time program on both main metrics in both scenarios** and is also better than "always SWITCH" and the rule-based controller with the same minimum green. High: mean queue 60.4 (best checkpoint) against 81.4 for fixed-time (25.9% lower) and mean total waiting time 2836 against 4400 (35.5% lower); Imbalance: 60.8 against 68.2 (10.9% lower) and 2915 against 3888 (25.0% lower). The gain over "always SWITCH" with the same minimum green is smaller (High 16.9% queue, 12.6% wait; Imbalance 3.6% queue, 6.1% wait), and in Imbalance it is of the order of the standard deviation over test seeds. This is one DRL seed, and the main protocol (30 s minimum green), where DQN does not beat fixed-time (items 3 and 5), is unchanged.

## 2. Setup

### 2.1 Simulation and control interface

- SUMO 1.28.0 with the TraCI bridge of the team (branch `maianh`). Simulation step 0.1 s; decision every 5 s.
- Only the main junction `joinedS_5707161152_6677677155_6677677160_6677677161_#2more` is controlled (as in the fixed-time and rule-based baselines of branch `maianh`). It has 9 phases and a 149 s cycle in the SUMO program; the four green phases are SUMO phases 0, 2, 5 and 7. The other two traffic lights of the network keep their own programs.
- Signal constraints: minimum green 30 s, maximum green 75 s (a change is forced at 75 s); a `SWITCH` request before the minimum green is ignored.
- Effective timing (from the signal controller of the bridge): yellow (6 s) and the 1 s all-red come from the SUMO program, but the length of each green is chosen by the controller, between the minimum and the maximum green, and a green can only end at a decision (every 5 s). A green starts 6 s after the previous change, so with a 30 s minimum the shortest possible green is 34 s (33 s after the all-red phase) and the shortest cycle is about 160 s, whereas the fixed-time program has 31 s greens and a 149 s cycle. No controller in this environment (DQN, rule-based, always SWITCH) can run the 149 s cycle (Section 3.7).
- Actions: `KEEP` the current green phase or `SWITCH` to the **next green phase in the fixed cycle 0 → 2 → 5 → 7 → 0** (same meaning as in the rule-based controller).

### 2.2 Traffic scenarios

`SUMO/O_cho_dua/scenarios/<Scenario>/` (branch `main`). Total demand and the four approaches (`demand_profile.csv`):

| Approach | Incoming edge | Lanes | Green phase |
|---|---|---:|---|
| Ton Duc Thang | `954341842#0` | 5 | 0 |
| Xa Dan | `1392245988#0` | 3 | 2 |
| Nguyen Luong Bang | `1262818190#0` | 2 | 5 |
| O Cho Dua | `711109718#1` | 4 | 7 |

| Scenario | Total demand | Per approach | Duration of the demand |
|---|---|---|---|
| Low | 1200 veh/h | 300 each (25%) | 3600 s |
| Medium | 3000 veh/h | 750 each (25%) | 3600 s |
| High | 5400 veh/h | 1350 each (25%) | 3600 s |
| Imbalance | 4200 veh/h | changes every 30 s; the busiest approach moves between the four approaches | **10800 s (3 hours)** |

In all scenarios: 50% straight, 25% left, 25% right per approach; vehicle mix about 80% motorcycles, 17% cars, 3% buses. Low, Medium and High are balanced; Imbalance keeps the total constant and moves the peak between approaches. Because the Imbalance scenario is three times longer, an episode has 2160 decisions and 2160 samples instead of 720.

### 2.3 DQN environment

- Observation (22 values, clipped to [0, 1]): for each of the four green phases, the queue, number of vehicles, mean waiting time per vehicle and mean speed of the incoming lanes served by that phase (16 values); a one-hot of the current green phase (4); whether the signal is in transition; elapsed green time. Scales: queue 85, vehicles 85, waiting time 260 s, speed 15 m/s. The scales were chosen from the "always SWITCH" diagnostic so that few steps are clipped in every scenario: with these scales at most about 5% of the steps are clipped for any feature (largest: waiting time of stage 2, 4.9% in Imbalance and 3.8% in High; queue and vehicle counts at most 1.4%). The 95th-percentile scales suggested by the diagnostic are 20/21/111 (Low), 37/40/218 (Medium), 80/82/249 (High) and 75/75/260 (Imbalance), so the shared scales are loose for Low and Medium.
- Reward (`total_wait`): $r = -\left(\frac{\text{halting vehicles}}{100} + \frac{\text{total waiting time}}{5000}\right)$ per decision (the same two quantities as the evaluation metrics).
- Algorithm: DQN from Stable-Baselines3, MLP with two hidden layers of 64 units, learning rate 1e-3, replay buffer 100,000, learning starts 1,000, batch size 64, discount 0.99, target update every 500 steps, epsilon from 1.0 to 0.05 over the first 30% of the training, 100,000 steps.
- One model per scenario and DRL seed.

### 2.4 Evaluation protocol

- Training traffic seeds 0 to 9; validation seeds 100, 101, 102 (every 10,000 steps; the best checkpoint is kept); test seeds 57, 367, 1024 (never used for training or selection).
- Metrics: `mean_queue`, `max_queue` (halting vehicles) and `mean_total_waiting_time`, `max_total_waiting_time` (sum of lane waiting times, seconds) over all incoming lanes of the controlled junction, sampled every 5 s from t = 0 (720 samples per episode; 2160 in Imbalance).
- Tables show mean ± sample standard deviation (n−1) over the three test seeds. When several DRL seeds exist, each is averaged over the test seeds first and the deviation is over DRL seeds.
- Fixed-time and rule-based numbers: `results/comparison_result/avg_ocd_result.md` of branch `maianh` (same test seeds and metric definitions; SUMO 1.28.0).

## 3. Results

### 3.1 Overview

![Overview](figures/fig_overview.png)

*Figure. Mean queue (left) and mean total waiting time (right) of each controller as a percentage of the fixed-time program (dashed line at 100%; lower is better; the vertical axis starts at 80%, not at 0). DQN: best validation checkpoint, mean over 3 DRL seeds, error bars = standard deviation over DRL seeds. Fixed-time, rule-based and always SWITCH: mean over the three test seeds.*

### 3.2 Results per scenario

DQN rows: mean ± standard deviation over 3 DRL seeds (0, 1, 2; each first averaged over the three test seeds). "best" = best validation checkpoint (the main result, chosen on validation seeds 100 to 102), "final" = model at the last training step. Per-seed values are in Section 3.5. The paragraphs below each table describe DRL seed 0 only.

**Low**

| Controller | mean_queue | max_queue | mean_total_waiting_time | max_total_waiting_time |
|---|---|---|---|---|
| Fixed-time | 18.63 ± 0.58 | 37.33 ± 2.08 | 769.97 ± 52.65 | 2004.23 ± 68.03 |
| Rule-based | 18.81 ± 0.68 | 40.67 ± 3.06 | 844.16 ± 34.91 | 2402.50 ± 394.19 |
| Always SWITCH | 20.02 ± 0.16 | 44.00 ± 2.65 | 936.46 ± 58.16 | 2488.67 ± 206.92 |
| DQN, best checkpoint (3 DRL seeds) | 19.44 ± 0.16 | 40.33 ± 0.58 | 856.59 ± 18.03 | 2195.32 ± 124.43 |
| DQN, final model (3 DRL seeds) | 19.86 ± 0.73 | 42.44 ± 1.35 | 914.05 ± 73.26 | 2410.83 ± 167.99 |

DRL seed 0: both DQN models differ from always SWITCH, but not by much: the signal changes phase in 12.4% of the decisions (12.5% for always SWITCH) while the best checkpoint requests SWITCH in 73% to 77% of the decisions and the final model in 30% to 33%. So the learned policy is still close to a short, almost fixed cycle; it differs from always SWITCH only in occasional extra KEEP decisions (our reading of these rates, not measured directly). A check on random observations (`check_policy.py`) gives 100% SWITCH for the final model (mean Q(SWITCH) − Q(KEEP) = +0.934) and 71.0% for the `s20` final model. This check samples random points of the observation space, mostly far from the states met in simulation, and the final model requests SWITCH in only 30% to 33% of the decisions in simulation, so the two do not contradict each other; the random-observation check is a weak proxy and is not used for conclusions.

The deviations over the three test seeds (0.5 to 0.7 for mean queue) are as large as the differences between DQN and the rule-based controller.

Variant with smaller observation scales (queue 20, vehicles 21, waiting time 111, the 95th-percentile scales for Low; `--tag s20`): final model 19.46 ± 0.55 / 40.33 ± 0.58 / 868.47 ± 33.29 / 2342.33 ± 95.48; its best checkpoint gives exactly the always-SWITCH numbers (20.02 / 44.00 / 936.46 / 2488.67). The smaller scales did not improve Low, so the shared scales 85/85/260 are kept for the other scenarios.

**Medium**

| Controller | mean_queue | max_queue | mean_total_waiting_time | max_total_waiting_time |
|---|---|---|---|---|
| Fixed-time | 39.11 ± 0.70 | 77.33 ± 1.15 | 1906.26 ± 67.94 | 5331.37 ± 353.31 |
| Rule-based | 41.57 ± 1.39 | 87.00 ± 5.00 | 2203.15 ± 192.10 | 5664.57 ± 1257.87 |
| Always SWITCH | 43.07 ± 2.53 | 89.00 ± 5.00 | 2379.82 ± 154.89 | 5904.63 ± 555.35 |
| DQN, best checkpoint (3 DRL seeds) | 43.07 ± 0.00 | 89.00 ± 0.00 | 2379.82 ± 0.00 | 5904.63 ± 0.00 |
| DQN, final model (3 DRL seeds) | 42.46 ± 1.06 | 88.67 ± 0.58 | 2306.40 ± 127.18 | 5805.66 ± 171.43 |

DRL seed 0: both DQN models give exactly the always-SWITCH numbers for every test seed. The signal changes phase in 12.5% of the decisions, as for always SWITCH, although the models request SWITCH in 85% to 90% of the decisions (best checkpoint) and 95% to 97% (final model): requests that arrive before the 30 s minimum green are ignored, so any policy that requests SWITCH this often behaves like always SWITCH. In this run DQN on Medium learned no policy beyond the constant one. `check_policy.py` on the final model: SWITCH on 100% of random observations (mean Q(SWITCH) − Q(KEEP) = +1.250); as for Low, this is a weak proxy. With these scales the waiting-time feature of stage 2 is clipped in 1.2% of the steps.

**High**

| Controller | mean_queue | max_queue | mean_total_waiting_time | max_total_waiting_time |
|---|---|---|---|---|
| Fixed-time | 81.43 ± 3.88 | 167.00 ± 2.00 | 4400.37 ± 210.85 | 11921.10 ± 1297.47 |
| Rule-based | 91.22 ± 5.94 | 175.00 ± 10.82 | 5535.34 ± 617.31 | 17033.20 ± 5863.25 |
| Always SWITCH | 88.63 ± 6.39 | 170.00 ± 10.15 | 5151.47 ± 305.81 | 12105.50 ± 921.50 |
| DQN, best checkpoint (3 DRL seeds) | 81.67 ± 2.64 | 162.56 ± 5.12 | 5202.62 ± 108.19 | 13716.82 ± 886.52 |
| DQN, final model (3 DRL seeds) | 86.05 ± 2.23 | 168.78 ± 1.58 | 5237.91 ± 124.31 | 13132.64 ± 914.55 |

DRL seed 0: the final model gives exactly the always-SWITCH numbers for every test seed (12.5% executed switches; it requests SWITCH in 89% to 91% of the decisions), so it is again equivalent to the constant policy. The best validation checkpoint is a different policy: it requests SWITCH in 46% to 49% of the decisions and executes 10.0% to 10.1%. Compared with fixed-time it has a lower mean queue (78.64 vs 81.43, +3.4%) and lower max queue (156.67 vs 167.00, +6.2%), but a higher mean total waiting time (5310.59 vs 4400.37, −20.7%) and higher max total waiting time (13991 vs 11921, −17.4%). Compared with the rule-based controller it is better on all four metrics (queue +13.8%, wait +4.1%, max total waiting time +17.9%). The queue difference to fixed-time is about one standard deviation of fixed-time (3.88) and the checkpoint was selected on validation seeds, so we do not claim that DQN beats fixed-time on queue length; the waiting-time deficit is clearly larger than the deviations. `check_policy.py` on the final model: SWITCH on 98.6% of random observations (mean Q(SWITCH) − Q(KEEP) = +1.588), a weak proxy. Clipping with the shared scales: wait_s2 3.4% (best) and 3.8% (final), queue/vehicle features of one stage at most 1.4%.

**Imbalance**

| Controller | mean_queue | max_queue | mean_total_waiting_time | max_total_waiting_time |
|---|---|---|---|---|
| Fixed-time | 68.23 ± 2.70 | 169.33 ± 11.59 | 3888.35 ± 264.13 | 12912.63 ± 395.82 |
| Rule-based | 73.45 ± 2.66 | 177.67 ± 12.42 | 4607.46 ± 210.39 | 14599.93 ± 1539.71 |
| Always SWITCH | 74.90 ± 4.36 | 182.67 ± 7.37 | 4695.78 ± 266.83 | 14313.67 ± 1474.16 |
| DQN, best checkpoint (3 DRL seeds) | 73.88 ± 2.26 | 178.33 ± 10.87 | 4599.81 ± 185.72 | 13743.68 ± 340.03 |
| DQN, final model (3 DRL seeds) | 73.83 ± 1.62 | 171.89 ± 9.45 | 4639.21 ± 196.57 | 14259.23 ± 385.58 |

DRL seed 0: the final model gives exactly the always-SWITCH numbers (12.5% executed switches; it requests SWITCH in 86% to 89% of the decisions). The best checkpoint requests SWITCH in 47% to 49% and executes 11.9% to 12.0%, but its results are not better than the final model on mean queue and mean total waiting time (76.37 vs 74.90 and 4791.38 vs 4695.78, differences smaller than the standard deviations), only on max queue and max total waiting time (177.33 vs 182.67; 14018 vs 14314, with a much smaller deviation, 245 vs 1474). Both are worse than the rule-based controller (best checkpoint: −4.0% queue, −4.0% wait) and clearly worse than fixed-time (best checkpoint: −11.9% queue, −23.2% wait; max queue −4.7%, max total waiting time −8.6%). `check_policy.py` on the final model: SWITCH on 95.3% of random observations (mean Q(SWITCH) − Q(KEEP) = +1.641), a weak proxy. Clipping with the shared scales: at most 4.9% (wait_s2, final model; 2.7% for the best checkpoint).

### 3.3 DQN versus rule-based and fixed-time

Relative improvement of DQN (mean over 3 DRL seeds) over the other controllers; positive means DQN is better. "queue" is `mean_queue`, "wait" is `mean_total_waiting_time`.

Best validation checkpoint (main result):

| Scenario | vs rule-based: queue / wait | vs fixed-time: queue / wait |
|---|---|---|
| Low | −3.3% / −1.5% | −4.3% / −11.2% |
| Medium | −3.6% / −8.0% | −10.1% / −24.8% |
| High | +10.5% / +6.0% | −0.3% / −18.2% |
| Imbalance | −0.6% / +0.2% | −8.3% / −18.3% |

Final model:

| Scenario | vs rule-based: queue / wait | vs fixed-time: queue / wait |
|---|---|---|
| Low | −5.6% / −8.3% | −6.6% / −18.7% |
| Medium | −2.1% / −4.7% | −8.6% / −21.0% |
| High | +5.7% / +5.4% | −5.7% / −19.0% |
| Imbalance | −0.5% / −0.7% | −8.2% / −19.3% |

Reading: DQN is worse than fixed-time in every row (the only exception is the mean queue in High, where the best checkpoint is equal within the deviations: 81.67 ± 2.64 against 81.43 ± 3.88). Against the rule-based controller the differences are smaller than or of the order of the standard deviations in Low and Imbalance (for example Imbalance, best checkpoint: queue 73.88 ± 2.26 against 73.45 ± 2.66), so we claim no difference there. The clear differences against the rule-based controller are Medium (worse) and High (better). With only 3 DRL seeds the deviations are rough.

### 3.4 Constant-policy diagnostic

"Always SWITCH" changes to the next green phase as soon as the minimum green allows (the signal actually changes in 12.5% of the decisions, as on Map_Nga_Tu). On this map it is worse than fixed-time in all four scenarios:

| Scenario | mean_queue vs fixed-time | mean_total_waiting_time vs fixed-time | mean_queue vs rule-based | mean_total_waiting_time vs rule-based |
|---|---|---|---|---|
| Low | +7.5% | +21.6% | +6.5% | +10.9% |
| Medium | +10.1% | +24.8% | +3.6% | +8.0% |
| High | +8.8% | +17.1% | −2.8% | −6.9% |
| Imbalance | +9.8% | +20.8% | +2.0% | +1.9% |

(Positive: always SWITCH is worse.) The opposite constant policy "always KEEP" was not evaluated.

### 3.5 Across DRL seeds

Per DRL seed (averaged over the three test seeds). "Requested" is the share of decisions with action SWITCH; "executed" is the share of decisions in which the signal actually changed phase (a request before the 30 s minimum green is ignored, so always SWITCH executes 12.5%).

| Scenario | DRL seed | Model | mean_queue | mean_total_waiting_time | SWITCH requested | SWITCH executed | Note |
|---|---|---|---|---|---|---|---|
| Low | 0 | best | 19.25 | 840.20 | 75% | 12.4% |  |
| Low | 0 | final | 19.20 | 848.64 | 31% | 12.4% |  |
| Low | 1 | best | 19.55 | 875.91 | 53% | 12.3% |  |
| Low | 1 | final | 19.74 | 900.31 | 97% | 12.5% |  |
| Low | 2 | best | 19.52 | 853.67 | 49% | 12.2% |  |
| Low | 2 | final | 20.64 | 993.20 | 87% | 11.8% |  |
| Medium | 0 | best | 43.07 | 2379.82 | 87% | 12.5% | same as always SWITCH |
| Medium | 0 | final | 43.07 | 2379.82 | 96% | 12.5% | same as always SWITCH |
| Medium | 1 | best | 43.07 | 2379.82 | 55% | 12.5% | same as always SWITCH |
| Medium | 1 | final | 41.23 | 2159.54 | 30% | 12.5% |  |
| Medium | 2 | best | 43.07 | 2379.82 | 100% | 12.5% | same as always SWITCH |
| Medium | 2 | final | 43.07 | 2379.82 | 100% | 12.5% | same as always SWITCH |
| High | 0 | best | 78.64 | 5310.59 | 48% | 10.1% |  |
| High | 0 | final | 88.63 | 5151.47 | 90% | 12.5% | same as always SWITCH |
| High | 1 | best | 82.94 | 5203.04 | 32% | 11.2% |  |
| High | 1 | final | 84.66 | 5380.36 | 67% | 11.3% |  |
| High | 2 | best | 83.44 | 5094.22 | 78% | 11.3% |  |
| High | 2 | final | 84.88 | 5181.89 | 68% | 11.4% |  |
| Imbalance | 0 | best | 76.37 | 4791.38 | 48% | 11.9% |  |
| Imbalance | 0 | final | 74.90 | 4695.78 | 88% | 12.5% | same as always SWITCH |
| Imbalance | 1 | best | 73.31 | 4587.48 | 49% | 12.2% |  |
| Imbalance | 1 | final | 74.63 | 4801.28 | 41% | 12.2% |  |
| Imbalance | 2 | best | 71.96 | 4420.55 | 65% | 12.5% |  |
| Imbalance | 2 | final | 71.96 | 4420.55 | 64% | 12.5% |  |

Observations:
- The variation between DRL seeds is small in Low (best checkpoint: mean queue 19.25 to 19.55) and moderate in High (78.64 to 83.44) and Imbalance (71.96 to 76.37). It is large in Medium for the final models: seeds 0 and 2 are always SWITCH (43.07, 2379.82) and seed 1 is a different policy (41.23, 2159.54; 30% requested), which is 5.4% higher mean queue and 13.3% higher mean total waiting time than fixed-time.
- Requesting SWITCH is not the same as switching: in Medium the best checkpoints request 55% to 100% of the time and all three give exactly the always-SWITCH numbers, because the executed rate is limited to 12.5% by the minimum green. A model that asks for SWITCH whenever the minimum green allows it behaves like the constant policy, whatever its requested rate.
- The best checkpoint is better than the final model in Low and High, about equal in Imbalance (73.88 against 73.83 mean queue; for seed 2 the two are the same result, 71.96 and 4420.55) and worse in Medium on average (because of seed 1). Selecting the checkpoint on validation seeds therefore helped in two of four scenarios and does not guarantee a good test result.
- Only one of the 24 models has a lower mean queue than fixed-time: High seed 0, best checkpoint (78.64 against 81.43), and its mean total waiting time is 20.7% higher (5310.59 against 4400.37). No model has a lower mean total waiting time than fixed-time in any scenario.

### 3.6 Training curves

![Low, DRL seed 0](figures/dqn_low_seed0.png)

*Figure. Episode return during training, Low, DRL seed 0 (light line: each episode; orange line: moving average over 5 episodes; returns are negative, higher is better). The return rises from about −330 to about −265 during the first 40 episodes and then fluctuates between about −255 and −290 (moving average) until the end (138 episodes), without further improvement. The plot shows the training return, which includes exploration, not test performance.*

![Medium, DRL seed 0](figures/dqn_medium_seed0.png)

*Figure. Episode return during training, Medium, DRL seed 0 (light line: each episode; orange line: moving average over 5 episodes; returns are negative, higher is better). The moving average rises from about −710 to about −590 over the first 47 episodes (with a dip to about −705 around episode 41), then fluctuates between about −590 and −660 until the end (138 episodes). The plot shows the training return, which includes exploration, not test performance.*

![High, DRL seed 0](figures/dqn_high_seed0.png)

*Figure. Episode return during training, High, DRL seed 0 (same layout as above). The moving average starts around −1600, falls to about −1920 around episode 33, rises to about −1280 by episode 55 and then stays between about −1290 and −1450 until the end (138 episodes). The plot shows the training return, which includes exploration, not test performance.*

![Imbalance, DRL seed 0](figures/dqn_imbalance_seed0.png)

*Figure. Episode return during training, Imbalance, DRL seed 0 (same layout as above; only 46 episodes because one episode lasts 3 h). The moving average falls from about −4060 to about −4160 (episode 13), rises to about −3790 by episode 20 and −3700 by episode 31, then stays between about −3660 and −3750 until the end. It is still noisy and has not clearly levelled off. The plot shows the training return, which includes exploration, not test performance.*

Curves for DRL seeds 1 and 2 are not included here (`python ../DRL/train_plot.py dqn_<scenario>_seed<k>` draws them).

### 3.7 Diagnostic: shorter minimum green

The fixed-time program has 31 s greens (cycle 149 s), but with a 30 s minimum green and decisions every 5 s the shortest green is 34 s and the shortest cycle about 160 s (Section 2.1). To test whether this explains why "always SWITCH" is worse than fixed-time (Section 3.4), the constant policy was evaluated again with a shorter minimum green (`min_green` in `TraCI/configs/traci.yaml`; everything else unchanged, test seeds 57, 367, 1024). Fixed-time results do not change (it does not use the minimum green).

| `min_green` | shortest green | phase change every | executed switch rate | cycle |
|---|---|---|---|---|
| 30 s (main protocol) | 34 s | 8 decisions (40 s) | 12.5% | about 160 s |
| 25 s | 29 s | 7 decisions (35 s) | 14.3% | about 140 s |
| 20 s | 24 s | 6 decisions (30 s) | 16.7% | about 120 s |

The executed rates measured in the runs (12.5%, 14.3%, 16.7%) agree with this timing. Results are in `results/constant/` (30 s), `results/constant_min_green25/` and `results/constant_min_green20/`.

Always SWITCH, mean over the three test seeds, with the fixed-time program (149 s cycle) for comparison:

| Scenario | Controller | mean_queue | mean_total_waiting_time |
|---|---|---|---|
| Low | always SWITCH, min green 30 s | 20.02 | 936.46 |
| | always SWITCH, min green 25 s | 17.17 | 656.31 |
| | always SWITCH, min green 20 s | 14.78 | 475.92 |
| | fixed-time | 18.63 | 769.97 |
| Medium | always SWITCH, min green 30 s | 43.07 | 2379.82 |
| | always SWITCH, min green 25 s | 38.70 | 1826.92 |
| | always SWITCH, min green 20 s | 36.78 | 1439.93 |
| | fixed-time | 39.11 | 1906.26 |
| High | always SWITCH, min green 30 s | 88.63 | 5151.47 |
| | always SWITCH, min green 25 s | 78.10 | 4049.61 |
| | always SWITCH, min green 20 s | 72.66 | 3243.59 |
| | fixed-time | 81.43 | 4400.37 |
| Imbalance | always SWITCH, min green 30 s | 74.90 | 4695.78 |
| | always SWITCH, min green 25 s | 68.59 | 3790.21 |
| | always SWITCH, min green 20 s | 63.05 | 3104.67 |
| | fixed-time | 68.23 | 3888.35 |

Details with the standard deviation over the three test seeds (relative improvement over fixed-time; positive means always SWITCH is better):

| Scenario | min green | mean_queue | vs fixed-time | mean_total_waiting_time | vs fixed-time |
|---|---|---|---|---|---|
| Low | 25 s | 17.17 ± 0.27 | +7.8% | 656.31 ± 24.85 | +14.8% |
| Low | 20 s | 14.78 ± 0.49 | +20.7% | 475.92 ± 22.04 | +38.2% |
| Medium | 25 s | 38.70 ± 0.45 | +1.0% | 1826.92 ± 21.87 | +4.2% |
| Medium | 20 s | 36.78 ± 0.32 | +6.0% | 1439.93 ± 38.30 | +24.5% |
| High | 25 s | 78.10 ± 5.26 | +4.1% | 4049.61 ± 108.24 | +8.0% |
| High | 20 s | 72.66 ± 8.50 | +10.8% | 3243.59 ± 349.08 | +26.3% |
| Imbalance | 25 s | 68.59 ± 4.45 | −0.5% | 3790.21 ± 349.39 | +2.5% |
| Imbalance | 20 s | 63.05 ± 1.59 | +7.6% | 3104.67 ± 9.30 | +20.2% |

Reading: in all four scenarios both metrics improve steadily as the minimum green, and with it the cycle, gets shorter (160 s, 140 s, 120 s), and the constant policy passes the fixed-time program: with 25 s it is better in Low and for the waiting time in High and about equal in Medium and Imbalance; with 20 s it is better than fixed-time in all four scenarios on both metrics (mean queue 6.0% to 20.7% lower, mean total waiting time 20.2% to 38.2% lower), by more than the standard deviations except for the mean queue in High (10.8% with a deviation of 8.5). So the gap between "always SWITCH" (and between DQN and the rule-based controller, which work under the same constraint) and fixed-time is largely caused by the shortest cycle allowed by the environment. It also means that the fixed-time program (equal 31 s greens, 149 s cycle) is not a strong baseline here: a constant policy with a short cycle beats it. These are results for a constant policy only; DQN and the rule-based controller with the 20 s minimum green are in Section 3.8. We did not test minimum greens below 20 s, and a short minimum green may not be acceptable for real intersections (for example for pedestrian crossing); this was not examined.

### 3.8 Extra experiment: DQN and rule-based with a 20 s minimum green (High and Imbalance)

Section 3.7 shows that a constant policy with a 20 s minimum green beats fixed-time. To see whether DQN also improves in that setting, DQN was trained and evaluated again with `min_green: 20` for **High and Imbalance only** (DRL seed 0, `--tag mg20`, same hyperparameters, reward and scales as the main protocol, 100,000 steps, validation seeds 100 to 102 for the best checkpoint, test seeds 57, 367, 1024). The rule-based controller of the team (branch `ann`, logs in `RuleBased/logs/o_cho_dua/min_green_20/`) was run with `min_green` 20 on the same test seeds, and its numbers were computed from the sample logs in the same way as the others (the same computation reproduces the min_green 30 numbers of Section 3.2: 91.22 / 5535.34 for High and 73.45 / 4607.46 for Imbalance). Every DQN summary file shows `bridge_settings.min_green = 20`. The main protocol of the project (30 s minimum green, Sections 3.1 to 3.6) is unchanged; Low and Medium were not run with 20 s.

Mean ± SD over the three test seeds (DQN: one DRL seed, so the SD is over test seeds only). "vs fixed-time" is the relative difference to the fixed-time program; positive means better (lower).

| Scenario | Controller (min green 20 s except fixed-time) | mean_queue | vs fixed-time | mean_total_waiting_time | vs fixed-time | executed switch rate |
|---|---|---|---|---|---|---|
| High | fixed-time | 81.43 ± 3.88 | | 4400.37 ± 210.85 | | |
| | always SWITCH | 72.66 ± 8.50 | +10.8% | 3243.59 ± 349.08 | +26.3% | 16.7% |
| | rule-based | 70.83 ± 2.05 | +13.0% | 3393.95 ± 197.50 | +22.9% | 16.2% |
| | DQN, final model | 61.59 ± 10.46 | +24.4% | 2897.02 ± 450.73 | +34.2% | 14.2% |
| | DQN, best checkpoint | 60.37 ± 6.05 | +25.9% | 2836.38 ± 246.53 | +35.5% | 14.4% |
| Imbalance | fixed-time | 68.23 ± 2.70 | | 3888.35 ± 264.13 | | |
| | always SWITCH | 63.05 ± 1.59 | +7.6% | 3104.67 ± 9.30 | +20.2% | 16.7% |
| | rule-based | 63.26 ± 3.77 | +7.3% | 3174.96 ± 344.32 | +18.3% | 16.1% |
| | DQN, final model | 61.05 ± 2.57 | +10.5% | 3036.09 ± 142.66 | +21.9% | 15.6% |
| | DQN, best checkpoint | 60.80 ± 2.97 | +10.9% | 2914.59 ± 133.65 | +25.0% | 16.4% |

DQN relative to the other controllers with the same minimum green (positive means DQN is better):

| Scenario | DQN model | vs always SWITCH: queue / wait | vs rule-based: queue / wait |
|---|---|---|---|
| High | final | +15.2% / +10.7% | +13.0% / +14.6% |
| High | best | +16.9% / +12.6% | +14.8% / +16.4% |
| Imbalance | final | +3.2% / +2.2% | +3.5% / +4.4% |
| Imbalance | best | +3.6% / +6.1% | +3.9% / +8.2% |

Maximum values (mean over test seeds of the per-run maximum):

| Scenario | Controller | max_queue | max_total_waiting_time |
|---|---|---|---|
| High | fixed-time | 167.00 | 11921.10 |
| | always SWITCH, 20 s | 146.67 | 9151.93 |
| | rule-based, 20 s | 152.33 | 9893.70 |
| | DQN final | 131.00 | 7494.93 |
| | DQN best | 128.67 | 7661.33 |
| Imbalance | fixed-time | 169.33 | 12912.63 |
| | always SWITCH, 20 s | 150.33 | 13051.47 |
| | rule-based, 20 s | 150.00 | 11500.70 |
| | DQN final | 153.33 | 11513.70 |
| | DQN best | 158.67 | 10885.33 |

Reading:
- With a 20 s minimum green DQN is better than the fixed-time program on mean queue and mean total waiting time in both scenarios: in High by 24% to 26% (queue) and 34% to 36% (wait), in Imbalance by 10% to 11% (queue) and 22% to 25% (wait). It is also better than "always SWITCH" and than the rule-based controller with the same minimum green, for both the best checkpoint and the final model, on both metrics (table above).
- Most of the gain over fixed-time comes from the shorter cycle, which "always SWITCH" and the rule-based controller also have (Section 3.7). What DQN adds on top is clear in High (13% to 17% lower queue and 11% to 16% lower wait than the 20 s constant and rule-based controllers) and small in Imbalance (2% to 8%). Per test seed (against "always SWITCH"): in High the final model is better on all three seeds for both metrics, and the best checkpoint on all three for the queue and on two of three for the wait (test seed 1024: −0.3%); in Imbalance the best checkpoint is better on all three seeds for both metrics, and the final model on all three for the queue and on two of three for the wait (test seed 1024: −2.4%). The standard deviations over test seeds are large (High, final model: 10.5 on a mean queue of 61.6), and with one DRL seed these differences should not be taken as exact.
- The rule-based controller with a 20 s minimum green switches at almost every opportunity (executed switch rate 16.1% to 16.2%, against 16.7% for "always SWITCH"), so it behaves almost like the constant policy, and its numbers are close to those of "always SWITCH" (differences within the standard deviations).
- DQN is not the constant policy here: in High it executes 14.2% to 14.4% of the switches (16.7% for "always SWITCH"), so it holds some greens longer, and its requested switch rate is only 35% (final) and 44% (best). In Imbalance it comes close to the constant policy (executed rate 15.6% for the final model and 16.4% for the best checkpoint, requested rate 54% and 76%), which fits its small gain there. The per-seed values are in `results/drl/dqn_<scenario>_seed0_mg20_eval.jsonl` and `..._best_eval.jsonl`.
- Maximum values: in High DQN has the lowest maximum queue and maximum waiting time. In Imbalance DQN has a lower maximum waiting time than fixed-time (−11% final, −16% best) but a slightly higher maximum queue than "always SWITCH" and the rule-based controller (153 to 159 against 150).

![High, DRL seed 0, min green 20 s](figures/dqn_high_seed0_mg20.png)

*Figure. Episode return during training, High, `min_green` 20 s, DRL seed 0 (light line: each episode; orange line: moving average over 5 episodes; returns are negative, higher is better). The moving average starts around −1170, is lowest (about −1190) around episode 8 and again around episode 24 (about −1170), rises to about −960 by episode 35 and then fluctuates between about −900 and −1060 until the end (138 episodes). Returns are not comparable with the 30 s curves because the dynamics are different. The plot shows the training return, which includes exploration, not test performance.*

![Imbalance, DRL seed 0, min green 20 s](figures/dqn_imbalance_seed0_mg20.png)

*Figure. Episode return during training, Imbalance, `min_green` 20 s, DRL seed 0 (same layout; 46 episodes because one episode lasts 3 h). The moving average starts around −3060, rises to about −2650 by episode 19, falls back to about −2830 around episode 25 and then stays between about −2650 and −2780 until the end. It is noisy and has not clearly levelled off. The plot shows the training return, which includes exploration, not test performance.*

Caveats: one DRL seed per scenario (the main protocol uses three); the best checkpoint is chosen on the validation seeds, and the final model is shown as well; Low and Medium were not run; the 20 s minimum green gives a 24 s shortest green, which may be too short for real intersections (for example pedestrian crossing) and was not examined for that. The result applies to this map and this setting and does not change the main-protocol results.

## 4. Discussion

Main result (3 DRL seeds per scenario): DQN does not beat the fixed-time program on this map, and the rule-based controller is itself worse than fixed-time (Section 3.4). Relative to the rule-based controller DQN is about equal in Low and Imbalance, worse in Medium and better in High. The learned policies stay close to the constant policy "always SWITCH": 7 of 24 models (3 best checkpoints, 4 final models) give exactly its numbers, and the others differ from it only by occasional KEEP decisions (executed switch rates 10.1% to 12.5% instead of 12.5%).

Points to check (hypotheses, not tested):
- The main identified cause is the timing constraint: with a 30 s minimum green and 5 s decisions the shortest cycle is about 160 s, against 149 s for the fixed-time program, and a constant policy with a 25 s minimum green (cycle about 140 s) already matches or beats fixed-time, and with 20 s (cycle about 120 s) it beats fixed-time clearly in all four scenarios (Section 3.7). The fixed-time program is therefore not a strong baseline on this map. With a 20 s minimum green (High and Imbalance only, one DRL seed) DQN does beat fixed-time and also the constant policy and the rule-based controller with the same minimum green, clearly in High and slightly in Imbalance (Section 3.8). So under the main protocol the limit of DQN seems to come mainly from the environment timing and not only from the learning; to be confirmed with more DRL seeds and with Low and Medium.
- Training length and exploration: the training curves of seed 0 are still noisy at the end (Imbalance has only 46 episodes of 3 h each), so longer training or different hyperparameters might change the picture. Only one hyperparameter setting and one observation scale were used (the smaller scale `s20` only on Low, seed 0, without improvement).
- On Map_Nga_Tu the changes of reward and scales (v2) removed clipping but did not improve the results; they were not tried on this map.
- The collapse to always SWITCH and the dependence of the final model on the seed show that the checkpoint choice and several DRL seeds are needed when reporting DQN.

## 5. Limitations

- Section 3.7 evaluates only the constant policy with 25 s and 20 s minimum green. Section 3.8 runs DQN and the rule-based controller with 20 s only for High and Imbalance, with one DRL seed for DQN; Low and Medium, 25 s, minimum greens below 20 s and shorter decision intervals were not tried.
- Only 3 test traffic seeds and 3 DRL seeds per scenario, so the standard deviations over DRL seeds (n = 3) are rough. The smaller-scale variant (`s20`) was tried only on Low, DRL seed 0. (Map_Nga_Tu used 5 DRL seeds for Imbalance.)
- One hyperparameter setting; observation scales chosen from the "always SWITCH" diagnostic and shared by all scenarios.
- Only the main junction is controlled; the other two lights follow their own programs.
- Fixed-time and rule-based results come from another team member (branch `maianh`, SUMO 1.28.0) and were not re-run; the rule-based results with a 20 s minimum green come from the same person (branch `ann`) and were only post-processed here.
- Imbalance lasts 3 hours, so its metrics are not directly comparable in scale with the one-hour scenarios.

## 6. Reproducibility

Run every command from the map folder (`cd O_Cho_Dua`); the code is in `../DRL/`. SUMO 1.28.0 (`eclipse-sumo`, `sumo-data`, `traci`, `sumolib`) for training and evaluation, as pinned in `requirements.txt`. `logs/` and `results/` are `O_Cho_Dua/logs/` and `O_Cho_Dua/results/`.

```
# train (default reward total_wait, scales 85/85/260)
python ../DRL/train_dqn.py --map o_cho_dua --scenario low --seed 0

# evaluate the final and the best-validation models on test seeds 57, 367, 1024
python ../DRL/evaluate.py --map o_cho_dua --scenario low --model logs/dqn_low_seed0_model
python ../DRL/evaluate.py --map o_cho_dua --scenario low --model logs/dqn_low_seed0_best_model

# constant policy and a check of the network on random observations
python ../DRL/evaluate.py --map o_cho_dua --scenario low --constant switch
python ../DRL/check_policy.py logs/dqn_low_seed0_model

# training curve
python ../DRL/train_plot.py dqn_low_seed0
```

Extra experiment with a 20 s minimum green (Section 3.8): set `min_green: 20` in `TraCI/configs/traci.yaml` for the runs and set it back to 30 afterwards.

```
python ../DRL/train_dqn.py --map o_cho_dua --scenario high --seed 0 --tag mg20
python ../DRL/evaluate.py --map o_cho_dua --scenario high --model logs/dqn_high_seed0_mg20_model
python ../DRL/evaluate.py --map o_cho_dua --scenario high --model logs/dqn_high_seed0_mg20_best_model
python ../DRL/train_plot.py dqn_high_seed0_mg20
# the same with --scenario imbalance
```

Result files: `results/drl/<model>_eval.jsonl` and `<model>_summary.json`, `results/constant/` for constant policies. Each run writes `logs/<name>_config.json` with its arguments, observation scales and package versions.
