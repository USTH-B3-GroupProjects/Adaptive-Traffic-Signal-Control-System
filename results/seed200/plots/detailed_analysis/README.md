# Seed 200 detailed analysis figures

Evaluation seeds: 201, 202, 203. Validation seed: 999.

All seven PNGs are saved at 300 DPI. Sizes below are measured after PNG verification.

| Figure | Description | Size (bytes) |
| --- | --- | ---: |
| [01_learning_curves_reward_and_val.png](01_learning_curves_reward_and_val.png) | Training reward (raw and display EMA alpha=0.10) and four-scenario seed999 validation reward; marks the best validation step. | 365035 |
| [02_tensorboard_losses_and_diagnostics.png](02_tensorboard_losses_and_diagnostics.png) | Nine TensorBoard scalar series; value loss and total loss use logarithmic Y axes. | 1154537 |
| [03_action_decision_and_override_matrix.png](03_action_decision_and_override_matrix.png) | Measured action audit: requested actions versus outcomes, executed KEEP/SWITCH percentages excluding NOOP, and completed green durations. | 332219 |
| [04_timeseries_3600s_all_scenarios.png](04_timeseries_3600s_all_scenarios.png) | Aligned 5-second trajectories averaged across evaluation seeds for all four methods and scenarios; arrivals are cumulative. | 5817685 |
| [05_per_seed_breakdown_201_202_203.png](05_per_seed_breakdown_201_202_203.png) | Individual evaluation-seed episode metrics for all four methods and scenarios. | 560332 |
| [06_ppo_best_vs_final_stability.png](06_ppo_best_vs_final_stability.png) | Best versus final PPO: mean, sample standard deviation (ddof=1), and coefficient of variation across evaluation seeds. | 439014 |
| [07_v1_to_v2_progression_comparison.png](07_v1_to_v2_progression_comparison.png) | Historical mean waiting for PPO seed107, seed710, seed100, and seed200; descriptive only because historical protocols differ. | 299683 |

See quality_checks.json for PNG checks and the action_audit directory under the evaluation root for replay evidence.
