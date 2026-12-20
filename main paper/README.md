# main paper — LIPM-MPC / SRBD-MPC in MuJoCo

This package implements the hierarchical controller used in the paper. The LIPM-MPC plans nominal CoM motion; the SRBD-MPC uses state feedback to optimize the stance contact wrench. The optional point-contact case changes only the SRBD contact model, not MuJoCo contact geometry.

## Contact models

- `line` (default; `results/scenario_1`): the SRBD QP uses five coordinates per active foot, `[Fx, Fy, Fz, My/a, Mz/a]`, at the line midpoint F. The commanded `Mx` is zero. The L1 friction constraints are the exact projection of the two endpoint force sets (15 N per endpoint and 30 N total per foot by default).
- `point` (`results/scenario_2`): one point per active foot, at that same F origin. The same QP enforces `My = Mz = 0` as hard equalities, leaving a force-only wrench. The force can still generate a moment about the CoM through its lever arm. With the default endpoint bounds, the zero-moment slice retains the same L1 friction pyramid and 30 N normal-force limit per foot. The implementation retains five QP slots and is not intended as a solve-time comparison with an independent three-variable formulation.

The planner, ZMP reference, contact schedule, references and common weights, simulator XML/collider, actuator model, and stance/swing controllers are unchanged. The six-component wrench interface and both CSV schemas are shared. In point mode all three **commanded** local moments are exactly zero; measured MuJoCo moments are not zeroed.

## Run the paper cases

From the repository root, with the existing project dependencies installed. The examples run headlessly; add `--gui` for the viewer. Both use 50 Hz control, 40/160 ms DSP/SSP, 8 mm swing height, and 0.4 s standing followed by 8 s of walking. The walking speed targets are 0.02, 0.06 and 0.04 m/s, with ramps starting at walking times 0, 2.4 and 5.6 s.

**Scenario 1: line contact.** For a baseline rerun without overwriting the archived files, write to a separate folder:

```bash
python -m "main paper.run" --contact-model line --variable --duration 8.4 --stand-time 0.4 --out "main paper/results/scenario_1_rerun"
```

**Scenario 2: one contact point per stance foot.**

```bash
python -m "main paper.run" --contact-model point --variable --duration 8.4 --stand-time 0.4 --out "main paper/results/scenario_2"
```

Point mode also defaults to `results/scenario_2` without `--out`. Legacy commands without `--contact-model` still use line contact. `--check-plan` checks only planner/command routing, not closed-loop behavior.

## Results and MATLAB plots

Each run writes `*_control.csv`, `*_physics.csv` and `*_summary.json`. The summary records the selected `contact_model`, the SRBD formulation and the effective settings. Check `stop` and `time_s` before interpreting tracking metrics: an early stop is a result, not a completed 8.4 s run.

To reuse a script under `main paper/matlab/`, set `case_name = 'scenario_2';` (or leave `scenario_1` for the baseline). Keep only one matching CSV per suffix in each result folder. `plot_joint_torques.m` reads `*_physics.csv`; the other existing plots read `*_control.csv`. Save any new figures under a separate folder if you want to preserve the baseline figures.

The existing line-contact formulation check can still be run from the repo root:

```bash
python -m "main paper.verify_line_contact"
```
