# foldcert

Metric-aware cross-validation feasibility certificates. When a grouped
split produces a fold where your metric is undefined (a single-class
test fold makes ROC AUC undefined, for example), two very different
things may have happened:

1. The splitter produced an invalid assignment even though a valid
   one exists. The failure is **repairable**.
2. No group-respecting split can satisfy the requirements, because
   the positives sit in too few groups, one group is too large, the
   class totals are too small, or no assignment of whole groups
   satisfies all bounds. The design is **impossible**, and trying another seed or
   another splitter will never fix it.

foldcert tells these apart, with a proof, whenever it can decide
within its search budget; otherwise it says UNKNOWN.

## Installation

From PyPI:

```bash
pip install foldcert
```

From a local checkout with `pip install .`.

## Quick start

```python
from foldcert import (certify, diagnose_split, verify_assignment,
                      Requirements)

y = [0, 1] * 5
groups = [i for i in range(5) for _ in range(2)]
fold_of_each_sample = [0] * len(y)

req = Requirements.for_metric("roc_auc")  # both classes in every
                                          # test and train fold
cert = certify(y, groups, n_splits=5, requirements=req)
print(cert.summary())
# FEASIBLE (method: constructive, search nodes: 0)
#   fingerprint: ...
#   [binary_presence_construction] binary presence requirements: ...

# Re-check the witness yourself; an empty list means no violation:
print(verify_assignment(y, groups, cert.assignment, 5, req))  # []

# Or diagnose a split some other splitter produced:
diag = diagnose_split(y, groups, fold_of_each_sample, n_splits=5,
                      requirements=req)
print(diag.status)  # REPAIRABLE
```

Every sample was assigned to fold 0, leaving four empty folds. A
valid alternative exists, and `diag.certificate.assignment`
contains it. Diagnosis statuses are VALID, REPAIRABLE,
IMPOSSIBLE, and UNDECIDED.

An impossible design reads like this:

```
INFEASIBLE (method: necessary_condition, search nodes: 0)
  fingerprint: ...
  [class_too_concentrated_in_groups] class 1 sits in 2 groups; counting
  at most 1 useful sample per group (a group lands in one fold) gives
  2, but 3 folds each need 1 (needs 3)
```

## Verdicts and what backs them

- **FEASIBLE** returns a witness assignment (`cert.assignment`, one
  fold index per sample, and `cert.group_assignment`). The witness is
  re-checked by a separate recount verifier (`verify_assignment`,
  which shares the bound translation) before
  the verdict is issued, and you can re-run that check yourself.
- **INFEASIBLE** returns reasons with the arithmetic. Most are
  violated necessary conditions, checkable in time linear in the
  dense group-by-class table: class
  totals against per-fold minima and maxima, oversized groups, the
  capped-contribution bound (a group lands in one fold, so toward
  that fold's class minimum it contributes at most the minimum), and
  a pairwise-exclusion bound (groups holding more than half a fold's
  capacity cannot share a fold). The rest come from an exact search
  that exhausted the remaining assignment space after sound pruning
  and fold-symmetry reduction. That certificate is reproducible by
  rerunning the same instance with sufficient search resources; a
  slower machine may return UNKNOWN. This is a reproducible
  search-exhaustion result, not a short independently checkable
  proof. The certificate carries an input fingerprint, which
  hashes label and group reprs, so equal labels with different
  reprs, such as numpy scalars, fingerprint differently, and
  distinct objects with the same repr can collide. The
  fingerprint is representation dependent, not a canonical or
  cross-process-stable identifier: composite identifiers such as
  frozensets can repr differently between processes.
- **UNKNOWN** means no definitive answer was reached within the
  search budget, or exact search was skipped (above 2000 groups)
  after the heuristic found no witness. It is never upgraded
  to a definitive verdict. A failed heuristic search is not evidence
  of infeasibility, and foldcert never treats it as such. This is the
  core soundness rule: definitive certificates must be correct, so
  hard instances answer UNKNOWN instead of guessing.

## Requirements

Certificates are relative to the stated bounds. Metric presets
encode conservative support policies, not every convention used
by every scoring library. In particular, `Requirements()` requires
per-class test presence but does not require two distinct classes;
use `Requirements.for_metric("roc_auc")` for the AUC policy.

`Requirements.for_metric` covers `roc_auc`, `balanced_accuracy`,
`sensitivity`, `specificity`, and `accuracy`, with
`min_per_class_test` / `min_per_class_train` parameters. Sensitivity and
specificity default to `pos_label=1` and `neg_label=0`; pass the
labels your data uses, since a preset naming an absent label is
infeasible for that label. For accuracy, only
min_per_class_train is configurable; min_per_class_test must
remain 1; any other value raises ValueError. All presets
apply the train minimum to every class in the class
list. The accuracy preset requires a non-empty test fold and, by
default, every class present in every train fold (`train_min`
applies to all classes). That train rule is a conservative
classifier-support policy, not a condition for computing accuracy;
set min_per_class_train=0 to drop it. For anything else,
state the bounds directly:

```python
Requirements(
    test_min={0: 5, 1: 5},     # per class, per test fold
    train_min=5,               # per class, per train fold
    max_fold_size=400,
)
```

Bounds are integers. A single int applies to every class in the
certificate class list, present classes plus classes named in any
mapping bound. A mapping names classes. A named class absent from
the data makes the instance infeasible only when a positive
minimum applies to it, from a mapping entry or a single int bound,
in the test fold or the train fold. An absent class with no
applicable positive minimum does not itself make the design
infeasible, and it is not silently dropped from the certificate
class list.
Train-side bounds reduce to test-fold bounds because a train fold is
the complement of its test fold: at least `t` of class `c` in every
train fold means at most `total_c - t` in every test fold. There are
no floating point tolerances anywhere in a certificate.

Groups are atomic: every sample sharing a group id lands in the same
test fold, so no group appears on both sides of any split. Pass
`groups=None` to treat each sample as its own group. All folds obey
the same bounds; asymmetric fold designs (one big test fold, say) are
out of scope for this version.

## How it decides

1. Necessary conditions, each a sound infeasibility proof, linear in the dense table,
   including a divisibility obstruction (fold counts are sums of whole
   group counts, so a gcd above 1 can rule out an interval that
   contains no multiple of it; the parity case is the simplest form).
2. A constructive exact fast path for binary presence requirements.
   For two classes, when the only binding requirements are that
   each test fold contain at least one sample of each class,
   feasibility is equivalent to each class occurring in at least k
   distinct groups, by explicit construction. This also covers
   the default one-per-class training minimum, which follows from
   test-fold presence when k is at least two.
3. A heuristic witness search (greedy plus local search, seeded
   restarts). It can only prove feasibility, by exhibiting a witness.
4. Exact backtracking with sound pruning only: capacity, aggregate
   deficit against remaining totals, capped contribution of remaining
   groups, aggregate remaining capacity, and fold symmetry (folds
   with identical count vectors are interchangeable). Exhaustion
   proves infeasibility. Budget exhaustion (`node_budget`,
   `time_budget`) returns UNKNOWN. Exact search is skipped above
   2000 groups, again returning UNKNOWN if the heuristic found no
   witness.

Grouped fold feasibility is NP-hard in general: it includes the
decision version of bin packing, even with a single class and only
a fold-size cap. Exact search can therefore become expensive, and
foldcert does not guarantee a definitive answer within a
user-specified search budget.
The design here is narrower: FEASIBLE only with a verified witness,
INFEASIBLE only with a violated necessary condition or an exhausted
exact search, and UNKNOWN when neither is established within the
search budget.

## Validation

`benchmarks/run_benchmark.py` scores foldcert against an independent
brute-force oracle on exhaustive enumeration plus seeded random
instances: every multiset
of 2 to 6 groups, excluding empty groups, with per-class counts in {0,1,2} at k=2 and k=3
under four requirement variants (23,952 cases), plus 250 seeded
larger instances with 8 or 9 groups at k=3 under tight bounds.
Result at version 0.1.0: zero incorrect definitive certificates, zero
invalid witnesses, zero UNKNOWN, exact agreement with the oracle on
all 24,202 binary-label cases. Of those, 400 contain a single class
(100 of them AUC cases counted as impossible), and 64 cases reach
exact search under the benchmark configuration. Each benchmark
instance uses heuristic_restarts=3, node_budget=200_000,
time_budget=10.0, and seed=0. The package defaults are 25
restarts, 200,000 nodes, and 30 seconds. All 24,202 instances
were decided under the benchmark configuration. Multiclass,
train_max, min_train_size, and max_train_size are covered by
unit tests rather than this benchmark. Small configurations
overlap some unit-test instances; this is an exhaustive oracle
check, not a held-out set. The generated instances and oracle
labels are deterministic. The reported verdict and method counts
were reproduced under the benchmark configuration; unusually slow
machines may exhaust the time budget. The wall times in
`benchmarks/results.md` are machine dependent and change per
run. The same benchmark
scores a greedy largest-group-to-smallest-fold baseline on the AUC
variant: of its 1,456 failures, 323 were repairable and 1,133 were
impossible designs, which is exactly the distinction a failed split
alone cannot make.

## Relation to existing tools

Comparison checked against the linked documentation on
2026-12-29 (splitkit 0.1.0, MSTTS 0.1.1, chemsplit 0.1.2).
Package behavior may change in later releases.

- [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html)'s
  grouped splitters (`StratifiedGroupKFold`,
  `GroupKFold`) construct assignments and perform basic input and
  feasibility checks, including checks on group and class counts.
  StratifiedGroupKFold documents an attempt to preserve class
  percentages "as much as possible". They do not generally decide
  whether a group-respecting assignment satisfying explicit
  metric-support bounds exists, or tell a bad draw from an
  impossible design.
- [trustcv](https://ki-smile.github.io/trustcv/reference/api.html)'s
  `check_fold_metric_feasibility()` is the closest
  prior art by name. It takes labels and already-constructed test
  indices per fold and returns per-fold feasibility flags and
  warnings. It receives no group ids, searches no alternative
  assignment and checks no train-side requirement. It checks
  supplied test folds rather than searching over alternative
  group assignments. A failed check does not establish that
  every group-respecting assignment would fail. foldcert
  addresses that design-level decision problem, subject to
  explicit bounds and search limits. foldcert's claim is narrowed accordingly: the
  decision procedure and certificates, not the diagnosis of a given
  fold.
- [chemsplit](https://pypi.org/project/chemsplit/) is a
  cheminformatics splitting library. It includes
  cluster-aware, constrained multitask splitting with per-task
  support checks and explicit infeasibility or relaxation
  handling, which overlaps with foldcert's grouped-support problem
  in that domain. foldcert instead exposes a general
  classification feasibility API: symmetric train and test bounds,
  an explicit undecided outcome, witness verification, and
  arithmetic infeasibility reasons.
- [splitkit](https://pypi.org/project/splitkit/) solves grouped
  splitting as balance optimization, with an exact mixed-integer
  strategy for supported instance sizes (proven optimum or
  incumbent plus bound) and a documented fallback to annealing
  for sufficiently many distinct group types. Classes present in
  fewer groups than splits are left out
  of its cost and listed in the report. Proving an optimal balance
  value is not the same proposition as deciding whether explicit
  metric-support bounds are satisfiable.
- [MSTTS](https://pypi.org/project/mstts/) uses CP-SAT with hard
  class-distribution windows for a two-way train/test split. Its
  documentation gives the same sentinel when no feasible split is
  found and when the 60-second solver limit is hit (None from
  get_row_selection, (None, None) from train_test_split). Its
  documented public return values do not distinguish proven
  infeasibility from solver timeout; foldcert exposes that
  distinction explicitly.
- [DataSAIL](https://pmc.ncbi.nlm.nih.gov/articles/PMC11978981/)
  (Nature Communications, 2025) formulates constrained
  splitting with ILP for leakage reduction and stratification. It
  is a relevant academic precedent for constrained dataset
  splitting; its objective and design contract differ from
  metric-support certification.
- [splitGraph](https://cran.r-project.org/web/packages/splitGraph/refman/splitGraph.html)
  is an R package with design-level diagnostics for candidate
  grouping constraints, including k-fold feasibility and minimum
  groups per outcome stratum. These overlap with foldcert's
  preliminary feasibility checks. foldcert additionally searches
  for assignments satisfying explicit per-class and fold-size
  bounds, returns verified witnesses, and distinguishes proven
  infeasibility from an unresolved search.
- General constraint solvers (for example CP-SAT) can encode this
  partition problem and prove infeasibility. foldcert is the
  domain-specific implementation: metric presets, human-readable counting
  certificates for the common obstructions, a repairable-vs-impossible
  diagnosis API, and no solver dependency. If your instance is large
  and tight and foldcert answers UNKNOWN, a CP-SAT encoding is the
  right escalation.

## Limits

- Symmetric folds only; every fold obeys the same bounds. Empty
  test folds are permitted only when the effective fold-size
  minimum and every effective per-class test minimum are zero,
  after translating train-side constraints. The defaults forbid
  empty folds.
- The time budget is a cooperative deadline for the search phases,
  not a hard wall-clock limit. The deadline starts after input
  normalization. Necessary-condition checks and binary
  construction are not interrupted, but their elapsed time counts
  against the remaining search budget. Witness verification and
  work between deadline checks can extend total runtime beyond
  the budget, so a definitive verdict can arrive after the
  nominal deadline. The necessary-condition proofs take linear
  time in the dense
  group-by-class representation, which is linear in the sample
  count for a fixed number of classes.
- Dense group-by-class and fold-by-class representations are each
  capped at 25M cells, and the fold count is capped at 100,000. Distinct groups and classes are counted before the
  dense table is built. The dimension checks reject oversized
  dense tables before allocation; they limit two major sources of
  memory growth, but are not a peak-memory guarantee. Verification,
  search, and certificate construction require additional memory.
- Labels and group ids are identified by equality and hashing
  together, so 1, True and 1.0 are the same label, and equal
  values must hash equal. NumPy datetime64 and timedelta64
  scalars are refused, because equal values in different units
  have hashed differently in some NumPy versions; convert
  temporal labels and group ids to strings or integers first.
  Normalize mixed-type labels before calling.
- Exact search temporarily raises the process-wide recursion limit
  and restores it after. That guard is not thread-safe, so run exact
  searches in one thread or one process per search.
- diagnose_split infers the fold count from the highest fold index
  used when n_splits is omitted, so trailing empty folds are missed,
  and an inferred count below 2 is raised to 2. Pass n_splits
  explicitly for such designs.
- Bounds are per class and per fold size. Covariate balance,
  temporal order, and multi-label stratification are out of scope.
- Exact-search infeasibility certificates are reproducible reruns,
  not short proofs.

## License

MIT. See LICENSE. Changes are listed in CHANGELOG.md and
citation metadata is in CITATION.cff.
