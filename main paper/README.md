# main paper — V7 / line-contact wrench MPC

Generated from local `main copy`; XML and shared actuator interface remain in the repository.
This is a candidate baseline, not a validated walking result.

- Motion planner, nominal ZMP, LIPM, body angular velocity, BAM, IK, gravity and velocity compensation retained.
- Contact F is now the midpoint of the same nominal line, shifted by signed b from the old projected E.
- Future contact positions are shifted in SRBD reference construction only, preserving the original LIPM planner.
- QP has five coordinates per active foot: Fx,Fy,Fz,My/a,Mz/a. Mx is zero at F.
- Exact projected L1 friction constraints retain 15 N per endpoint and 30 N per foot by default.
- Regularization is changed to a diagonal wrench cost with 0.5 factor and original r_force. No claim of identical closed-loop performance.
- Reconstructed endpoint forces are for validation/roundoff cleanup only; not extra QP variables.
- The six-slot wrench interface remains for existing virtual work/logging. Mx slot is identically zero for commanded wrench.
- Ground truth measured wrench remains full six-dimensional, not forced to zero.
- Added end-of-control-interval angular velocity and LIPM ZMP logging. Nominal ZMP planner is unchanged.

From repo root:

```powershell
python -m "main paper.verify_line_contact"
python -m "main paper.test_standing_controller" --case stand --duration 4 --gui
python -m "main paper.run" --vx 0.02 --duration 6 --gui --out "main paper/results/vx20"
python -m "main paper.run" --vx 0.06 --duration 6 --gui --out "main paper/results/vx60"
python -m "main paper.run" --variable --duration 18 --gui --out "main paper/results/variable"
```
Remove --gui for headless runs. Do not reuse previous baseline data as evidence for this formulation.
