# Policy Stability in Multi-Objective Reinforcement Learning Under Changing Preference Weights

MSc dissertation, University of Portsmouth. How does a frozen reinforcement learning policy respond when preferences change partway through an episode?

The experiment uses a synthetic meal-planning environment with 99 meals, 21 decisions per episode and three objectives: cost, nutrition and waste. A preference-conditioned DQN is compared with fixed-weight DQN specialists, a greedy immediate-reward policy and a random valid-action policy. The final run used five seeds across seven fixed-preference scenarios, three abrupt shifts and three gradual shifts, covering 13,650 evaluation episodes.

## Findings

- The greedy baseline achieved the highest scalarised return in the matched fixed-preference comparisons.
- Cost and nutrition shifts generally improved their target objective immediately. Waste shifts showed initial deficits and sensitivity to the attainment threshold.
- The evaluation tracks objective-specific returns, behavioural drift, deficit and attainment, and specialist gaps. These metrics help explain behaviour that an episode-level scalar return can obscure.

![Abrupt preference shifts scored against the target weights](results/plots/report_abrupt_target_rescored.png)

[Fixed-preference results](results/tables/report_fixed_comparators_main.csv) · [Preference-shift results](results/tables/report_shift_pc_main.csv) · [Final run protocol](FINAL_RUN.md)

## Run locally

From the repository root, create a virtual environment with `python -m venv .venv`. Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash. The commands below were checked with Python 3.12.

```sh
python -m pip install -r requirements.txt
python -m pytest -k "not testFinalRunDimensionsAndRawValidity"
python scripts/smokeTest.py
```

The test filter runs the 33 checks supported by this checkout. The remaining test reads the original evaluation logs. The smoke run trains and evaluates the policies with a small configuration and writes to `outputs/`. For a fresh run with the dissertation configuration:

```sh
python scripts/runAllMvp.py --config configs/final_v2.yaml
```

## Dissertation artifacts

The repository includes selected tables and figures from `final_v2-20260706-174833` and the [resolved configuration](outputs/results/final_v2-20260706-174833/resolvedConfig.yaml). To regenerate those exact report artifacts, restore the locked run's `outputs/` from the original submission archive before following [FINAL_RUN.md](FINAL_RUN.md). The original raw logs and checkpoint history live in the dissertation archive. Restore them under the corresponding `outputs/` directories to validate the locked run. After restoring the two evaluation CSVs under `outputs/logs/final_v2-20260706-174833/`, run `python -m pytest` to include the original log-validation test.

The synthetic environment is designed to isolate how policies respond to preference changes. The specialists are empirical comparators, and the paired non-dominance analysis applies to the evaluated policies.
