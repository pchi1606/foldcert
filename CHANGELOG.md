# Changelog

## 0.1.0

Initial release of metric-aware cross-validation feasibility
certificates.

- `certify` returns FEASIBLE with a verified witness, INFEASIBLE
  with a violated necessary condition or exhausted exact search,
  or UNKNOWN when search limits prevent a decision.
- `diagnose_split`: distinguishes valid splits, repairable
  failures, impossible designs, and undecided cases.
- Group-aware integer bounds, metric presets, constructive
  binary-presence checks, and budgeted exact search.
