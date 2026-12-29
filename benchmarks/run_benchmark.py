"""Exhaustive enumeration plus seeded random instances: foldcert vs oracle.

Labels come from exhaustive enumeration of every group-to-fold
assignment, implemented here independently of the solver (it shares no
code with foldcert.core beyond the public API). Two suites:

1. Exhaustive small grouped configurations: every multiset of 2 to 6
   groups whose (negatives, positives) counts lie in {0,1,2}^2 minus
   (0,0), at k=2 and k=3, under four requirement variants.
2. Random larger configurations: 250 seeded instances with 8 or 9
   groups at k=3 under randomized bounds.

Small configurations overlap some unit-test instances; this suite is
an exhaustive oracle check, not a held-out set. The headline
number is incorrect definitive certificates: FEASIBLE where the oracle
says infeasible (or with an invalid witness), plus INFEASIBLE where
the oracle exhibits a feasible assignment. UNKNOWN is counted
separately and is not an error, but at these sizes it should be zero.

A naive baseline is also scored on suite 1 variant A: assign groups
largest first to the currently smallest fold (a GroupKFold-style
greedy). Its failures split into repairable (oracle feasible) and
impossible (oracle infeasible), which is the distinction foldcert
exists to make.

Run: python benchmarks/run_benchmark.py
Writes benchmarks/results.json and benchmarks/results.md.
Exits nonzero if any definitive certificate is incorrect or any
case in these fixed suites returns UNKNOWN. UNKNOWN is reported
separately as a completeness regression.
"""

from __future__ import annotations

import itertools
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from foldcert import Requirements, Verdict, certify  # noqa: E402


def oracle_feasible(group_counts, k, lo, hi, lo_size, hi_size):
    # min_classes needs no oracle arm: an absent class with a minimum
    # of 1 already forces infeasible through lo, so ignoring it here
    # cannot change the oracle verdict.
    for assign in itertools.product(range(k), repeat=len(group_counts)):
        counts = [[0, 0] for _ in range(k)]
        sizes = [0] * k
        for (neg, pos), f in zip(group_counts, assign):
            counts[f][0] += neg
            counts[f][1] += pos
            sizes[f] += neg + pos
        if all(lo_size <= sizes[f] <= hi_size
               and lo[0] <= counts[f][0] <= hi[0]
               and lo[1] <= counts[f][1] <= hi[1] for f in range(k)):
            return True
    return False


def expand(group_counts):
    y, groups = [], []
    for gi, (neg, pos) in enumerate(group_counts):
        y += [0] * neg + [1] * pos
        groups += [gi] * (neg + pos)
    return y, groups


def variants(group_counts, k):
    """(name, Requirements, oracle lo, oracle hi, lo_size, hi_size)."""
    totals = (sum(c[0] for c in group_counts),
              sum(c[1] for c in group_counts))
    n = sum(totals)
    out = []
    # A: ROC AUC definability, test and train.
    out.append(("auc", Requirements.for_metric("roc_auc"),
                (1, 1), (totals[0] - 1, totals[1] - 1), 1, n))
    # B: at least 2 positives per test fold, train minimum 1.
    out.append(("auc_pos2",
                Requirements(test_min={0: 1, 1: 2}, train_min=1),
                (1, 2), (totals[0] - 1, totals[1] - 1), 1, n))
    # C: AUC plus a fold-size cap one above the even split.
    cap = math.ceil(n / k) + 1
    out.append(("auc_size_cap",
                Requirements(test_min={0: 1, 1: 1}, train_min={0: 1, 1: 1},
                             max_fold_size=cap),
                (1, 1), (totals[0] - 1, totals[1] - 1), 1, cap))
    # D: explicit test maxima and a minimum fold size.
    out.append(("explicit_bounds",
                Requirements(test_min={0: 1, 1: 1},
                             test_max={0: max(0, totals[0] - 2),
                                       1: max(0, totals[1] - 1)},
                             min_fold_size=2),
                (1, 1), (max(0, totals[0] - 2), max(0, totals[1] - 1)), 2, n))
    return out


def greedy_baseline_valid(group_counts, k, lo, hi, lo_size, hi_size):
    order = sorted(range(len(group_counts)),
                   key=lambda i: -(group_counts[i][0] + group_counts[i][1]))
    counts = [[0, 0] for _ in range(k)]
    sizes = [0] * k
    for i in order:
        f = min(range(k), key=lambda f: sizes[f])
        counts[f][0] += group_counts[i][0]
        counts[f][1] += group_counts[i][1]
        sizes[f] += group_counts[i][0] + group_counts[i][1]
    return all(lo_size <= sizes[f] <= hi_size
               and lo[0] <= counts[f][0] <= hi[0]
               and lo[1] <= counts[f][1] <= hi[1] for f in range(k))


def oracle_witness_valid(group_counts, assignment, groups, k, lo, hi,
                         lo_size, hi_size):
    """Check a witness with this file's own bounds, no package code."""
    if assignment is None or len(assignment) != len(groups):
        return False
    fold_of_group = {}
    for g, f in zip(groups, assignment):
        if type(f) is not int or not 0 <= f < k:
            return False
        if fold_of_group.setdefault(g, f) != f:
            return False
    counts = [[0, 0] for _ in range(k)]
    sizes = [0] * k
    for (neg, pos), g in zip(group_counts, dict.fromkeys(groups)):
        f = fold_of_group[g]
        if not 0 <= f < k:
            return False
        counts[f][0] += neg
        counts[f][1] += pos
        sizes[f] += neg + pos
    return all(lo_size <= sizes[f] <= hi_size
               and lo[0] <= counts[f][0] <= hi[0]
               and lo[1] <= counts[f][1] <= hi[1] for f in range(k))


def score(cases):
    stats = {
        "cases": 0, "oracle_feasible": 0, "oracle_infeasible": 0,
        "verdict_feasible": 0, "verdict_infeasible": 0, "verdict_unknown": 0,
        "incorrect_definitive": 0, "invalid_witness": 0,
        "methods": {},
        "single_class_cases": 0,
    }
    start = time.monotonic()
    for group_counts, k, req, lo, hi, lo_size, hi_size in cases:
        if sum(c[0] for c in group_counts) == 0 or \
                sum(c[1] for c in group_counts) == 0:
            stats["single_class_cases"] += 1
        y, groups = expand(group_counts)
        cert = certify(y, groups, n_splits=k, requirements=req,
                       heuristic_restarts=3, node_budget=200_000,
                       time_budget=10.0)
        expected = oracle_feasible(group_counts, k, lo, hi, lo_size, hi_size)
        stats["cases"] += 1
        stats["oracle_feasible" if expected else "oracle_infeasible"] += 1
        stats["methods"][cert.method] = stats["methods"].get(cert.method, 0) + 1
        if cert.verdict is Verdict.FEASIBLE:
            stats["verdict_feasible"] += 1
            valid = oracle_witness_valid(group_counts, cert.assignment,
                                         groups, k, lo, hi, lo_size,
                                         hi_size)
            if not valid:
                stats["invalid_witness"] += 1
            if not expected or not valid:
                # One wrong certificate counts once, even when it is
                # both oracle-infeasible and an invalid witness.
                stats["incorrect_definitive"] += 1
        elif cert.verdict is Verdict.INFEASIBLE:
            stats["verdict_infeasible"] += 1
            if expected:
                stats["incorrect_definitive"] += 1
        else:
            stats["verdict_unknown"] += 1
    stats["seconds"] = round(time.monotonic() - start, 2)
    return stats


def main():
    types = [(a, b) for a in range(3) for b in range(3) if (a, b) != (0, 0)]
    exhaustive_cases = []
    baseline = {"cases": 0, "greedy_valid": 0,
                "greedy_failed_but_feasible": 0,
                "greedy_failed_and_impossible": 0}
    for g in range(2, 7):
        for group_counts in itertools.combinations_with_replacement(types, g):
            group_counts = list(group_counts)
            for k in (2, 3):
                for name, req, lo, hi, lo_size, hi_size in variants(
                        group_counts, k):
                    exhaustive_cases.append(
                        (group_counts, k, req, lo, hi, lo_size, hi_size))
                    if name == "auc":
                        expected = oracle_feasible(
                            group_counts, k, lo, hi, lo_size, hi_size)
                        valid = greedy_baseline_valid(
                            group_counts, k, lo, hi, lo_size, hi_size)
                        baseline["cases"] += 1
                        if valid:
                            baseline["greedy_valid"] += 1
                        elif expected:
                            baseline["greedy_failed_but_feasible"] += 1
                        else:
                            baseline["greedy_failed_and_impossible"] += 1

    rng = random.Random(20261225)
    random_cases = []
    for _ in range(250):
        g = rng.choice((8, 9))
        group_counts = []
        for _ in range(g):
            neg, pos = rng.randint(0, 6), rng.randint(0, 6)
            if neg == 0 and pos == 0:
                pos = 1
            group_counts.append((neg, pos))
        k = 3
        totals = (sum(c[0] for c in group_counts),
                  sum(c[1] for c in group_counts))
        n = sum(totals)
        lo = (rng.randint(2, 5), rng.randint(2, 5))
        hi = (max(0, totals[0] - rng.randint(0, 2)),
              max(0, totals[1] - rng.randint(0, 2)))
        lo_size = max(0, n // k - rng.randint(0, 2))
        hi_size = min(n, math.ceil(n / k) + rng.randint(0, 1))
        req = Requirements(test_min={0: lo[0], 1: lo[1]},
                           test_max={0: hi[0], 1: hi[1]},
                           min_fold_size=lo_size, max_fold_size=hi_size)
        random_cases.append((group_counts, k, req, lo, hi, lo_size, hi_size))

    results = {
        "exhaustive": score(exhaustive_cases),
        "random_larger": score(random_cases),
        "greedy_baseline_auc_variant": baseline,
    }
    here = Path(__file__).resolve().parent
    if "--check" not in sys.argv:
        (here / "results.json").write_text(
            json.dumps(results, indent=2) + "\n")

    lines = [
        "# foldcert benchmark results",
        "",
        "Exhaustive enumeration plus seeded random instances, scored",
        "against an independent brute-force oracle (see",
        "run_benchmark.py). Incorrect definitive",
        "means FEASIBLE against an infeasible oracle, an invalid witness,",
        "or INFEASIBLE against a feasible oracle.",
        "",
    ]
    lines += [
        f"Limits: binary-label cases only, {results['exhaustive']['single_class_cases'] + results['random_larger']['single_class_cases']} of which contain a single class. Exhaustive suite: 2 to 6 groups,",
        "per-class counts in {0,1,2} excluding empty groups, k of 2 or 3. Random suite: 8 or 9",
        "groups at k=3. Small configurations overlap some unit-test",
        "instances; this is an exhaustive oracle check, not held out.",
        "Wall times are machine dependent.",
        "Multiclass, per-class training maxima and training-set size",
        "bounds (train_max, min_train_size,",
        "max_train_size) are covered only by unit tests, not here.",
        "",
    ]
    for suite in ("exhaustive", "random_larger"):
        s = results[suite]
        lines += [
            f"## {suite}",
            "",
            f"- cases: {s['cases']} "
            f"(oracle feasible {s['oracle_feasible']}, "
            f"oracle infeasible {s['oracle_infeasible']})",
            f"- verdicts: FEASIBLE {s['verdict_feasible']}, "
            f"INFEASIBLE {s['verdict_infeasible']}, "
            f"UNKNOWN {s['verdict_unknown']}",
            f"- incorrect definitive certificates: "
            f"{s['incorrect_definitive']} "
            f"(invalid witnesses: {s['invalid_witness']})",
            f"- methods: {s['methods']}",
            f"- wall time: {s['seconds']}s",
            "",
        ]
    b = baseline
    lines += [
        "## greedy baseline (exhaustive suite, AUC variant)",
        "",
        f"- cases: {b['cases']}, greedy valid: {b['greedy_valid']}",
        f"- greedy failed but a valid split exists (repairable): "
        f"{b['greedy_failed_but_feasible']}",
        f"- greedy failed and no valid split exists (impossible): "
        f"{b['greedy_failed_and_impossible']}",
        "",
    ]
    if "--check" not in sys.argv:
        (here / "results.md").write_text("\n".join(lines))
    print(json.dumps(results, indent=2))
    total_wrong = sum(results[s]["incorrect_definitive"]
                      for s in ("exhaustive", "random_larger"))
    total_unknown = sum(results[s]["verdict_unknown"]
                        for s in ("exhaustive", "random_larger"))
    if total_wrong:
        print(f"FAIL: {total_wrong} incorrect definitive certificates",
              file=sys.stderr)
        return 1
    if total_unknown:
        # This fixed suite is small enough to decide every case; an
        # UNKNOWN here is a completeness regression, kept separate
        # from the soundness count above.
        print(f"FAIL: {total_unknown} UNKNOWN verdicts on a suite "
              "that must decide every case", file=sys.stderr)
        return 1
    print("PASS: zero incorrect definitive certificates, zero UNKNOWN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
