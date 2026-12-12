# Simple Intersection — LLM Experiment Notes

## Evaluated version
- Model: qwen3:4b-instruct-2507-q4_K_M.
- System prompt: V3.
- Observation: original traffic data with decision_context_v1.
- Model action labels: EXTEND_CURRENT_GREEN / ADVANCE_TO_NEXT_GROUP.
- Controller actions after mapping: KEEP / SWITCH.
- Decision interval: 5 s; minimum/maximum green: 30/75 s.

## Development and evaluation
- Seed 2026 was used for iterative development.
- Seeds 2027 and 2028 were used to check the frozen candidate.
- Seeds 57, 367 and 1024 were used for comparison with existing baselines.
- The comparison seeds had previously been inspected during V1 evaluation;
  they were not a fully unseen test set.

## Findings versus LLM V1
- Low: all four metrics were unchanged.
- Medium: maximum total waiting time decreased by 4.50%;
  the two mean metrics increased slightly.
- High: maximum queue decreased by 4.88%;
  the other three metrics increased.
- Imbalance: all four metrics decreased by approximately 43.89–56.77%.

## Findings versus RB
- Low: all four metrics matched RB.
- Medium: performance was close to RB, with mixed changes.
- High: results varied across seeds; three aggregated metrics were worse.
- Imbalance: aggregated reductions were:
  - Mean queue: 6.95%.
  - Maximum queue: 11.98%.
  - Mean total waiting time: 7.53%.
  - Maximum total waiting time: 15.43%.

## Interpretation and limitations
- Improvements were strongest under imbalanced demand.
- V3 did not consistently outperform RB across all scenarios or seeds.
- V3 versus V1 measures the combined effects of prompt changes,
  observation presentation and action labels.
- Replay experiments diagnosed action sensitivity but did not directly
  measure closed-loop traffic performance.
- Results are descriptive statistics over three comparison seeds;
  statistical significance has not been established.