# Final Run Lock

Final run id: `final_v2-20260706-174833`

This run is the dissertation code-lock source. The stored raw logs and checkpoint tensors are locked inputs and must not be regenerated for the corrected report artifacts.

## Locked Inputs

- `outputs/logs/final_v2-20260706-174833/eval_step_logs.csv`
- `outputs/logs/final_v2-20260706-174833/eval_episode_logs.csv`
- `outputs/logs/final_v2-20260706-174833/train_episode_logs.csv`
- `outputs/logs/final_v2-20260706-174833/meal_catalogue.csv`
- `outputs/checkpoints/final_v2-20260706-174833/*.pt`
- `outputs/results/final_v2-20260706-174833/resolvedConfig.yaml`

Corrected report tables and figures are derived from the existing evaluation logs only. Existing-run evaluation commands load the stored `resolvedConfig.yaml`; they must not generate a replacement meal catalogue for this final run.

## Final Protocol

- 5 training/evaluation seeds: `101`, `202`, `303`, `404`, `505`
- 13 evaluation scenarios
- 30 evaluation episodes per model, seed, and scenario
- 21 steps per episode
- 13,650 evaluation episodes
- 286,650 evaluation steps
- Gradual source phase: steps `0-7`
- Gradual transition phase: steps `8-13`
- Gradual fully active target phase: steps `14-20`
- Mixed-shift training was disabled: `training.mixed_shift_training: false`
- Shock evaluation is an isolated optional extension and was not part of the final protocol

## Corrected Metric Names

- Main drift metric: `slotActionDriftL1`
  - Computed by pooling all 30 episodes within each seed.
  - Pre/post action distributions are computed separately for breakfast, lunch, and dinner.
  - The reported value is the average of the three slot-level L1 distances.
  - `fixedBalancedTemporalSlotActionDriftL1` is an equivalent fixed-balanced temporal reference, not a fully paired shifted-trajectory comparator.
- Category drift: `categoryDriftL1`
  - Computed with the same seed-pooled, slot-level pre/post protocol.
- Immediate recovery effect: `targetWeightedImmediateChange`
  - Defined as post-shift target-weighted reward minus pre-shift target-weighted reward.
- Recovery metrics:
  - `initialDeficitPresent`
  - `recoveryRequired`
  - `recoveryObserved`
  - `recoveryTimeWhenRequired`
  - `initialPerformanceDeficit`
  - `targetWeightedDeficitArea`
  - `recoveryRequired` is true only when initial post-target rolling target-weighted reward is below `recovery_threshold * preTargetMean`.
  - `targetWeightedDeficitArea` is computed from the same rolling target-weighted reward series used for recovery detection.
- Specialist adaptation comparator: `postTargetSpecialistGapMean`
  - Defined as fixed specialist post-target mean reward minus tested policy post-target mean reward.
  - It is an empirical learned-specialist comparison, not optimal-specialist regret.
- Non-dominance metric: paired empirical non-dominance
  - Computed within `scenarioId + seed + evalEpisodeId + evalEnvSeed`.
  - It is not true Pareto-front learning and should not be described as Pareto coverage.

## Final Dissertation Report Artifacts

The reporting layer derives the final dissertation evidence from the locked evaluation logs without retraining or reevaluating checkpoints. Full-episode shift trajectories are additionally re-scored using each scenario's final target-weight vector, providing one constant utility definition across source, transition, and target phases. For abrupt scenarios this target-rescored reward equals contemporaneous `scalarReward` from step `11` onward; for gradual scenarios it equals `scalarReward` from step `14` onward.

Main Results tables:

- `report_fixed_tradeoffs_main.csv` / `.md`
- `report_fixed_comparators_main.csv` / `.md`
- `report_shift_pc_main.csv` / `.md`
- `report_recovery_waste_sensitivity.csv` / `.md`
- `report_metric_complementarity.csv` / `.md`
- `report_shift_trajectory_profile.csv` / `.md` is the seed-first source table for the shift trajectory figures.

Main Results figures, each written as PNG and PDF:

- `report_fixed_objective_response`
- `report_abrupt_target_rescored`
- `report_gradual_target_response`
- `report_multidimensional_shift_profile`
- `report_paired_non_dominance_heatmap`

The trajectory and figure uncertainty follows the same statistical hierarchy as the report tables: evaluation episodes are averaged within each training seed first, then mean and standard deviation are calculated across the five seed-level estimates (`n_runs = 5`).

## Regeneration Commands

Regenerate corrected derived artifacts without retraining or reevaluating:

```bash
python scripts/regenerateReports.py --config configs/final_v2.yaml --run-id final_v2-20260706-174833
```

Validate the regenerated artifact set:

```bash
python scripts/checkArtifacts.py --config configs/final_v2.yaml --run-id final_v2-20260706-174833
```

The integrity manifest is written to:

```text
outputs/results/final_v2-20260706-174833/integrity_manifest.csv
```

It includes locked raw logs, checkpoint tensors, stored run manifests, and source-file hashes for the code/config/docs/tests/scripts used to regenerate derived outputs.
