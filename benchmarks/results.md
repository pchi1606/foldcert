# foldcert benchmark results

Exhaustive enumeration plus seeded random instances, scored
against an independent brute-force oracle (see
run_benchmark.py). Incorrect definitive
means FEASIBLE against an infeasible oracle, an invalid witness,
or INFEASIBLE against a feasible oracle.

Limits: binary-label cases only, 400 of which contain a single class. Exhaustive suite: 2 to 6 groups,
per-class counts in {0,1,2} excluding empty groups, k of 2 or 3. Random suite: 8 or 9
groups at k=3. Small configurations overlap some unit-test
instances; this is an exhaustive oracle check, not held out.
Wall times are machine dependent.
Multiclass, per-class training maxima and training-set size
bounds (train_max, min_train_size,
max_train_size) are covered only by unit tests, not here.

## exhaustive

- cases: 23952 (oracle feasible 18079, oracle infeasible 5873)
- verdicts: FEASIBLE 18079, INFEASIBLE 5873, UNKNOWN 0
- incorrect definitive certificates: 0 (invalid witnesses: 0)
- methods: {'necessary_condition': 5840, 'constructive': 4855, 'heuristic': 13224, 'exact_search': 33}
- wall time: 7.53s

## random_larger

- cases: 250 (oracle feasible 218, oracle infeasible 32)
- verdicts: FEASIBLE 218, INFEASIBLE 32, UNKNOWN 0
- incorrect definitive certificates: 0 (invalid witnesses: 0)
- methods: {'heuristic': 210, 'exact_search': 31, 'necessary_condition': 9}
- wall time: 1.42s

## greedy baseline (exhaustive suite, AUC variant)

- cases: 5988, greedy valid: 4532
- greedy failed but a valid split exists (repairable): 323
- greedy failed and no valid split exists (impossible): 1133
