import itertools
import json
import random

import pytest

from foldcert import (
    Requirements,
    Verdict,
    certify,
    diagnose_split,
    verify_assignment,
)


def expand(group_counts):
    """[(neg, pos), ...] per group -> (y, groups)."""
    y, groups = [], []
    for gi, (neg, pos) in enumerate(group_counts):
        y += [0] * neg + [1] * pos
        groups += [f"g{gi}"] * (neg + pos)
    return y, groups


AUC = Requirements.for_metric("roc_auc")


def test_feasible_witness_verified():
    y, groups = expand([(3, 1), (2, 2), (4, 0), (1, 3), (2, 1), (3, 2)])
    cert = certify(y, groups, n_splits=3, requirements=AUC)
    assert cert.verdict is Verdict.FEASIBLE
    assert verify_assignment(y, groups, cert.assignment, 3, AUC) == []
    assert len(cert.fold_counts) == 3
    for fc in cert.fold_counts:
        assert fc["counts"][0] >= 1 and fc["counts"][1] >= 1
        assert fc["train_counts"][0] >= 1 and fc["train_counts"][1] >= 1
    json.dumps(cert.to_dict())


def test_too_few_positive_bearing_groups_is_impossible():
    # Plenty of positives, but they sit in 2 groups and k=3 folds each
    # need a positive. No splitter can fix this.
    y, groups = expand([(0, 10), (0, 10), (5, 0), (5, 0), (5, 0), (5, 0)])
    cert = certify(y, groups, n_splits=3, requirements=AUC)
    assert cert.verdict is Verdict.INFEASIBLE
    codes = [r.code for r in cert.reasons]
    assert "class_too_concentrated_in_groups" in codes


def test_insufficient_total():
    y, groups = expand([(5, 1), (5, 1), (5, 0), (5, 0)])
    cert = certify(y, groups, n_splits=3, requirements=AUC)
    assert cert.verdict is Verdict.INFEASIBLE
    assert "insufficient_class_total" in [r.code for r in cert.reasons]


def test_oversized_group_against_size_cap():
    y, groups = expand([(20, 20), (2, 2), (2, 2), (2, 2)])
    req = Requirements(test_min=1, max_fold_size=10)
    cert = certify(y, groups, n_splits=2, requirements=req)
    assert cert.verdict is Verdict.INFEASIBLE
    assert "oversized_group" in [r.code for r in cert.reasons]


def test_train_minimum_binds_through_complement():
    # 3 positives total, k=2: each test fold needs 1 and each train
    # fold needs 1, so each test fold holds at most 2. Feasible only
    # if positives are spread across groups; here they are in one.
    y, groups = expand([(4, 3), (4, 0), (4, 0)])
    cert = certify(y, groups, n_splits=2, requirements=AUC)
    assert cert.verdict is Verdict.INFEASIBLE
    y, groups = expand([(2, 1), (2, 1), (2, 1), (2, 0)])
    cert = certify(y, groups, n_splits=2, requirements=AUC)
    assert cert.verdict is Verdict.FEASIBLE
    for fc in cert.fold_counts:
        assert fc["train_counts"][1] >= 1


def test_contradictory_bounds():
    y, groups = expand([(3, 3), (3, 3)])
    req = Requirements(test_min=2, train_min=5)
    cert = certify(y, groups, n_splits=2, requirements=req)
    assert cert.verdict is Verdict.INFEASIBLE
    assert "contradictory_class_bounds" in [r.code for r in cert.reasons]


def test_exact_search_proves_infeasible_beyond_necessary_conditions():
    # Group sizes 6,6,6,5,5 with fold size exactly 14 and k=2 is a
    # partition impossibility no counting bound above catches:
    # subsets summing to 14 do not exist (6+6=12, 6+5=11, 6+6+5=17).
    y, groups = expand([(3, 3), (3, 3), (3, 3), (2, 3), (3, 2)])
    req = Requirements(test_min=1, min_fold_size=14, max_fold_size=14)
    cert = certify(y, groups, n_splits=2, requirements=req,
                   heuristic_restarts=0)
    assert cert.verdict is Verdict.INFEASIBLE
    assert cert.method == "exact_search"
    assert cert.reasons[0].code == "exact_search_exhausted"


def test_budget_exhaustion_is_unknown_never_infeasible():
    y, groups = expand([(3, 3), (3, 3), (3, 3), (2, 3), (3, 2)])
    req = Requirements(test_min=1, min_fold_size=14, max_fold_size=14)
    cert = certify(y, groups, n_splits=2, requirements=req,
                   heuristic_restarts=0, node_budget=1)
    assert cert.verdict is Verdict.UNKNOWN
    assert cert.assignment is None


def test_diagnose_repairable_vs_impossible_vs_valid():
    y, groups = expand([(3, 1), (2, 2), (4, 0), (1, 3), (2, 1), (3, 2)])
    good = certify(y, groups, n_splits=3, requirements=AUC)
    diag = diagnose_split(y, groups, good.assignment, 3, AUC)
    assert diag.status == "VALID"
    # All samples in fold 0: folds 1 and 2 are empty, but a repair exists.
    diag = diagnose_split(y, groups, [0] * len(y), 3, AUC)
    assert diag.status == "REPAIRABLE"
    assert diag.violations
    assert verify_assignment(
        y, groups, diag.certificate.assignment, 3, AUC) == []
    # Impossible design: positives concentrated in too few groups.
    y2, groups2 = expand([(0, 10), (0, 10), (5, 0), (5, 0), (5, 0)])
    diag = diagnose_split(y2, groups2, [i % 3 for i in range(len(y2))],
                          3, AUC)
    assert diag.status == "IMPOSSIBLE"


def test_diagnose_group_split_across_folds_is_violation():
    y, groups = expand([(2, 2), (2, 2), (2, 2), (2, 2)])
    assignment = [0, 0, 1, 1] + [0] * 4 + [1] * 4 + [0] * 4
    diag = diagnose_split(y, groups, assignment, 2, AUC)
    assert "group_split_across_folds" in [v.code for v in diag.violations]
    assert diag.status == "REPAIRABLE"


def test_no_groups_each_sample_atomic():
    y = [0, 1] * 10
    cert = certify(y, None, n_splits=5, requirements=AUC)
    assert cert.verdict is Verdict.FEASIBLE
    assert verify_assignment(y, None, cert.assignment, 5, AUC) == []


def test_multiclass_and_string_labels():
    y, groups = [], []
    for gi in range(9):
        for label in ("a", "b", "c"):
            y.append(label)
            groups.append(gi)
    cert = certify(y, groups, n_splits=3, requirements=AUC)
    assert cert.verdict is Verdict.FEASIBLE
    assert set(cert.classes) == {"a", "b", "c"}


def test_metric_presets():
    assert Requirements.for_metric("sensitivity").test_min == {1: 1}
    assert Requirements.for_metric("specificity").test_min == {0: 1}
    assert Requirements.for_metric("accuracy").test_min == 0
    with pytest.raises(ValueError):
        Requirements.for_metric("not_a_metric")


def test_sensitivity_only_needs_positives_in_test():
    # Negatives in one group only: AUC impossible at k=3. Sensitivity
    # definability alone (positives in each test fold, no train
    # requirement) is feasible, but the sensitivity preset also
    # requires both classes in every train fold, and the fold holding
    # all 30 negatives leaves its train set with no negatives, so the
    # preset verdict is infeasible too, for the train-side reason.
    y, groups = expand([(30, 0), (0, 2), (0, 2), (0, 2), (0, 2)])
    req = Requirements(test_min={1: 1}, train_min=0)
    cert = certify(y, groups, n_splits=3, requirements=req)
    assert cert.verdict is Verdict.FEASIBLE
    cert = certify(y, groups, n_splits=3,
                   requirements=Requirements.for_metric("sensitivity"))
    assert cert.verdict is Verdict.INFEASIBLE
    cert = certify(y, groups, n_splits=3, requirements=AUC)
    assert cert.verdict is Verdict.INFEASIBLE


def test_absent_class_named_in_bounds_is_not_silently_dropped():
    y, groups = expand([(0, 3), (0, 3), (0, 3), (0, 3)])
    req = Requirements(test_min={0: 1, 1: 1})
    cert = certify(y, groups, n_splits=2, requirements=req)
    assert cert.verdict is Verdict.INFEASIBLE
    # Single-class data can never support ROC AUC, preset says so.
    cert = certify(y, groups, n_splits=2, requirements=AUC)
    assert cert.verdict is Verdict.INFEASIBLE
    assert cert.reasons[0].code == "too_few_classes"


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        certify([], None, n_splits=2)
    with pytest.raises(ValueError):
        certify([0, 1], ["a"], n_splits=2)
    with pytest.raises(ValueError):
        certify([0, 1, 0, 1], None, n_splits=1)
    with pytest.raises(ValueError):
        certify([0, float("nan"), 1, 0], None, n_splits=2)
    with pytest.raises(ValueError):
        Requirements(test_min=-1)
    with pytest.raises(ValueError):
        Requirements(test_min=True)


def test_fingerprint_stable_and_input_sensitive():
    y, groups = expand([(2, 2), (2, 2), (2, 2), (2, 2)])
    a = certify(y, groups, n_splits=2, requirements=AUC)
    b = certify(y, groups, n_splits=2, requirements=AUC)
    assert a.fingerprint == b.fingerprint
    y2 = list(y)
    y2[0] = 1
    c = certify(y2, groups, n_splits=2, requirements=AUC)
    assert c.fingerprint != a.fingerprint


def _oracle_feasible(group_counts, k, lo, hi, lo_size, hi_size):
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


def test_random_small_instances_match_brute_force_oracle():
    rng = random.Random(12345)
    checked = 0
    for _ in range(300):
        g = rng.randint(2, 7)
        group_counts = []
        for _ in range(g):
            neg, pos = rng.randint(0, 3), rng.randint(0, 3)
            if neg == 0 and pos == 0:
                pos = 1
            group_counts.append((neg, pos))
        k = rng.randint(2, 3)
        totals = (sum(c[0] for c in group_counts),
                  sum(c[1] for c in group_counts))
        n = sum(totals)
        lo = (rng.randint(0, 2), rng.randint(0, 2))
        hi = (max(0, totals[0] - rng.randint(0, 1)),
              max(0, totals[1] - rng.randint(0, 1)))
        lo_size = rng.randint(0, 3)
        hi_size = n - rng.randint(0, 2)
        req = Requirements(
            test_min={0: lo[0], 1: lo[1]},
            test_max={0: hi[0], 1: hi[1]},
            min_fold_size=lo_size, max_fold_size=hi_size)
        y, groups = expand(group_counts)
        cert = certify(y, groups, n_splits=k, requirements=req,
                       heuristic_restarts=3, node_budget=100_000)
        expected = _oracle_feasible(group_counts, k, lo, hi,
                                    lo_size, hi_size)
        assert cert.verdict is not Verdict.UNKNOWN, (group_counts, k, lo, hi)
        assert (cert.verdict is Verdict.FEASIBLE) == expected, (
            group_counts, k, lo, hi, lo_size, hi_size, cert.summary())
        if cert.verdict is Verdict.FEASIBLE:
            assert verify_assignment(y, groups, cert.assignment, k, req) == []
        checked += 1
    assert checked == 300


def test_parity_divisibility_obstruction():
    # Three groups of (2, 2), k=2, need 3 of each class per fold:
    # totals and support pass, but every fold count is even.
    y, groups = expand([(2, 2), (2, 2), (2, 2)])
    req = Requirements(test_min={0: 3, 1: 3}, train_min=0)
    cert = certify(y, groups, n_splits=2, requirements=req)
    assert cert.verdict is Verdict.INFEASIBLE
    assert "divisibility_obstruction" in [r.code for r in cert.reasons]


def test_binary_presence_construction_and_multiclass_triangle():
    # Binary presence: support condition is exact.
    y, groups = expand([(5, 0), (0, 5), (1, 1), (4, 0), (0, 4)])
    cert = certify(y, groups, n_splits=3, requirements=AUC)
    assert cert.verdict is Verdict.FEASIBLE
    assert cert.method == "constructive"
    # Multiclass triangle: each class in 2 groups, k=2, all classes in
    # both folds is impossible (two-coloring a triangle).
    y = ["a", "b", "b", "c", "c", "a"]
    groups = [0, 0, 1, 1, 2, 2]
    cert = certify(y, groups, n_splits=2, requirements=AUC,
                   heuristic_restarts=0)
    assert cert.verdict is Verdict.INFEASIBLE


def test_greedy_failure_repairable_fixture():
    # A=(0 neg,5 pos), B=(5,3), C=(1,2): putting A alone in a fold
    # leaves it single-class, but A+C | B works.
    y, groups = expand([(0, 5), (5, 3), (1, 2)])
    assignment = [0] * 5 + [1] * 8 + [1] * 3
    diag = diagnose_split(y, groups, assignment, 2, AUC)
    assert diag.status == "REPAIRABLE"
    assert verify_assignment(
        y, groups, diag.certificate.assignment, 2, AUC) == []


def test_random_multiclass_instances_match_oracle():
    rng = random.Random(999)
    for _ in range(200):
        g = rng.randint(2, 7)
        k = rng.randint(2, 3)
        group_counts = []
        for _ in range(g):
            c = tuple(rng.randint(0, 2) for _ in range(3))
            if sum(c) == 0:
                c = (1, 0, 0)
            group_counts.append(c)
        totals = [sum(c[i] for c in group_counts) for i in range(3)]
        n = sum(totals)
        lo = [rng.randint(0, 2) for _ in range(3)]
        hi = [max(0, totals[i] - rng.randint(0, 1)) for i in range(3)]
        lo_size = rng.randint(0, 3)
        hi_size = n - rng.randint(0, 2)
        req = Requirements(
            test_min={i: lo[i] for i in range(3)},
            test_max={i: hi[i] for i in range(3)},
            min_fold_size=lo_size, max_fold_size=hi_size)
        y, groups = [], []
        for gi, c in enumerate(group_counts):
            for cls in range(3):
                y += [cls] * c[cls]
                groups += [gi] * c[cls]
        cert = certify(y, groups, n_splits=k, requirements=req,
                       heuristic_restarts=3)
        expected = False
        for assign in itertools.product(range(k), repeat=g):
            counts = [[0] * 3 for _ in range(k)]
            sizes = [0] * k
            for c, f in zip(group_counts, assign):
                for i in range(3):
                    counts[f][i] += c[i]
                sizes[f] += sum(c)
            if all(lo_size <= sizes[f] <= hi_size and all(
                    lo[i] <= counts[f][i] <= hi[i] for i in range(3))
                   for f in range(k)):
                expected = True
                break
        assert cert.verdict is not Verdict.UNKNOWN
        assert (cert.verdict is Verdict.FEASIBLE) == expected, (
            group_counts, k, lo, hi, lo_size, hi_size)


def test_verifier_and_diagnosis_enforce_min_classes():
    # Regression: verify_assignment once ignored min_classes, so a
    # single-class dataset could be diagnosed VALID for ROC AUC while
    # certify correctly proved INFEASIBLE on the same problem.
    violations = verify_assignment([0, 0], None, [0, 1], 2, AUC)
    assert "too_few_classes" in [v.code for v in violations]
    diag = diagnose_split([0, 0], None, [0, 1], 2, AUC)
    assert diag.status == "IMPOSSIBLE"
    assert certify([0, 0], None, 2, AUC).verdict is Verdict.INFEASIBLE


class _Index:
    """Integer-like scalar, standing in for numpy integer types."""

    def __init__(self, value):
        self.value = value

    def __index__(self):
        return self.value


def test_integer_like_fold_indices_accepted_and_k_inferred():
    diag = diagnose_split([0, 0, 0], None,
                          [_Index(0), _Index(1), _Index(2)],
                          requirements=Requirements(max_fold_size=1,
                                                    test_min=0))
    assert diag.status == "VALID"
    assert diag.certificate.n_splits == 3
    with pytest.raises(ValueError):
        diagnose_split([0, 0], None, ["a", "b"])


def test_fingerprint_distinguishes_min_classes():
    a = certify([0, 0], None, 2,
                Requirements(train_min=1, min_classes=1))
    b = certify([0, 0], None, 2,
                Requirements(train_min=1, min_classes=2))
    assert a.verdict is Verdict.FEASIBLE
    assert b.verdict is Verdict.INFEASIBLE
    assert a.fingerprint != b.fingerprint


def test_to_dict_does_not_collide_distinct_labels():
    cert = certify([1, "1", "1", 1], [1, "1", 1, "1"], n_splits=2)
    assert cert.verdict is Verdict.FEASIBLE
    exported = cert.to_dict()
    assert len(exported["classes"]) == 2
    assert len(exported["group_assignment"]) == 2
    for fc in exported["fold_counts"]:
        assert sum(c["count"] for c in fc["counts"]) == fc["size"]
    json.dumps(exported)


def test_non_native_nan_rejected():
    from decimal import Decimal
    with pytest.raises(ValueError):
        certify([0, 0], [Decimal("NaN"), Decimal("NaN")], n_splits=2)
    with pytest.raises(ValueError):
        certify([Decimal("NaN"), 0, 1, 1], None, n_splits=2)


def test_budget_validation_and_actual_node_count():
    with pytest.raises(ValueError):
        certify([0, 1, 0, 1], None, 2, node_budget=-1)
    with pytest.raises(ValueError):
        certify([0, 1, 0, 1], None, 2, time_budget=float("nan"))
    cert = certify([0] * 1100, None, 2, time_budget=0,
                   heuristic_restarts=0)
    assert cert.verdict is Verdict.UNKNOWN
    assert cert.search_nodes < 200_000


def test_requirements_mappings_immutable():
    req = Requirements(test_min={0: 1})
    with pytest.raises(TypeError):
        req.test_min[0] = -100


def test_absent_named_class_zero_minimum_is_feasible():
    cert = certify([0, 1, 0, 1], None, 2,
                   Requirements(test_min={0: 1, 1: 1, 2: 0}))
    assert cert.verdict is Verdict.FEASIBLE
    cert = certify([0, 1, 0, 1], None, 2,
                   Requirements(test_min={0: 1, 1: 1, 2: 1}))
    assert cert.verdict is Verdict.INFEASIBLE


def test_memory_guard_fires_before_dense_table():
    # 6000 groups x 6000 classes exceeds 25M cells. The guard counts
    # distinct values first, so this returns at once instead of
    # allocating the quadratic table.
    with pytest.raises(ValueError, match="25M cells"):
        certify(list(range(6000)), list(range(6000)), 2, Requirements())


def test_diagnose_split_trailing_empty_fold_needs_n_splits():
    y, groups = expand([(2, 2), (2, 2), (2, 2)])
    assignment = [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0]
    diag = diagnose_split(y, groups, assignment, 3, AUC)
    assert diag.status != "VALID"


def test_numpy_integer_size_bounds_are_canonicalized():
    np = pytest.importorskip("numpy")
    req = Requirements(min_classes=np.int64(2), min_fold_size=np.int64(1),
                       max_fold_size=np.int64(12),
                       min_train_size=np.int64(1),
                       max_train_size=np.int64(12))
    for value in (req.min_classes, req.min_fold_size, req.max_fold_size,
                  req.min_train_size, req.max_train_size):
        assert type(value) is int
    cert = certify([0, 1, 0, 1, 0, 1], None, 2, req)
    assert cert.verdict is Verdict.FEASIBLE


def test_requirements_pickle_and_deepcopy_round_trip():
    import copy
    import pickle
    req = Requirements.for_metric("sensitivity")
    assert pickle.loads(pickle.dumps(req)) == req
    assert copy.deepcopy(req) == req
    with pytest.raises(TypeError):
        pickle.loads(pickle.dumps(req)).test_min[1] = 9


def test_time_budget_bounds_heuristic_phase():
    import time
    y, groups = [], []
    for gi in range(2000):
        y += [0, 1]
        groups += [gi, gi]
    start = time.monotonic()
    cert = certify(y, groups, n_splits=150,
                   requirements=Requirements(test_min=2),
                   time_budget=0.1, heuristic_restarts=25)
    elapsed = time.monotonic() - start
    assert elapsed < 2.0
    assert cert.verdict is not Verdict.INFEASIBLE


def test_train_size_and_train_max_bounds():
    y, groups = expand([(2, 2)] * 4)
    # Each fold holds 2 groups (size 8); train complement size 8.
    cert = certify(y, groups, 2, Requirements(
        test_min=1, train_max={0: 4, 1: 4},
        min_train_size=8, max_train_size=8))
    assert cert.verdict is Verdict.FEASIBLE
    cert = certify(y, groups, 2, Requirements(
        test_min=1, min_train_size=9))
    assert cert.verdict is Verdict.INFEASIBLE
    cert = certify(y, groups, 2, Requirements(
        test_min=1, max_train_size=7))
    assert cert.verdict is Verdict.INFEASIBLE
    cert = certify(y, groups, 2, Requirements(
        test_min=1, train_max={0: 3, 1: 4}))
    assert cert.verdict is Verdict.INFEASIBLE


def test_diagnose_wrong_length_raises_and_verify_reports_all_splits():
    y, groups = expand([(1, 1), (1, 1), (1, 1)])
    with pytest.raises(ValueError, match="length"):
        diagnose_split(y, groups, [0, 1], 2, AUC)
    violations = verify_assignment(y, groups, [0, 1, 0, 1, 0, 0], 2, AUC)
    split = [v for v in violations if v.code == "group_split_across_folds"]
    assert len(split) == 2


def test_fold_by_class_memory_guard():
    with pytest.raises(ValueError, match="25M cells"):
        certify(list(range(500)), [0] * 500, 100_000, Requirements())


def test_accuracy_preset_rejects_test_knob():
    with pytest.raises(ValueError, match="accuracy"):
        Requirements.for_metric("accuracy", min_per_class_test=5)


def test_diagnose_float_fold_indices_raise():
    y, groups = expand([(1, 1), (1, 1)])
    with pytest.raises(ValueError, match="integers"):
        diagnose_split(y, groups, [0.0, 0.0, 1.0, 1.0], 2, AUC)
    violations = verify_assignment(
        [0, 1, 0], ["g", "g", "g"], [0, 1, 2], 3, Requirements())
    split = [v for v in violations if v.code == "group_split_across_folds"]
    assert split[0].details["folds"] == [0, 1, 2]


def test_none_labels_and_groups_rejected():
    with pytest.raises(ValueError, match="None"):
        certify([0, None, 1, 0], None, 2, Requirements())
    with pytest.raises(ValueError, match="None"):
        certify([0, 1, 0, 1], ["a", None, "b", "b"], 2, Requirements())


def test_diagnose_bad_options_raise_even_when_valid():
    y, groups = expand([(1, 1), (1, 1)])
    with pytest.raises(ValueError):
        diagnose_split(y, groups, [0, 0, 1, 1], 2, AUC, node_budget=-1)
    with pytest.raises(TypeError):
        diagnose_split(y, groups, [0, 0, 1, 1], 2, AUC, node_buget=1)


def test_time_budget_validation_shared():
    np = pytest.importorskip("numpy")
    y, groups = expand([(1, 1), (1, 1)])
    assert certify(y, groups, 2, AUC, time_budget=np.int64(5)).feasible
    assert diagnose_split(
        y, groups, [0, 0, 1, 1], 2, AUC,
        time_budget=np.int64(5)).status == "VALID"
    with pytest.raises(ValueError, match="time_budget must be"):
        diagnose_split(y, groups, [0, 0, 1, 1], 2, AUC,
                       time_budget=10 ** 19)


def _codes(reasons):
    return [r.code for r in reasons]


@pytest.mark.parametrize("code,y,groups,k,req", [
    ("contradictory_size_bounds", [0, 1, 0, 1], None, 2,
     Requirements(test_min=0, min_fold_size=3, max_fold_size=2)),
    ("excess_class_total", [0, 0, 0, 0, 1, 1], None, 2,
     Requirements(test_min=0, test_max={0: 1})),
    ("insufficient_samples", [0, 1], None, 2,
     Requirements(test_min=0, min_fold_size=2)),
    ("excess_samples", [0, 1, 0, 1, 0, 1], None, 2,
     Requirements(test_min=0, max_fold_size=2)),
    ("too_few_groups", [0, 1, 0, 1], ["a", "a", "b", "b"], 3,
     Requirements(test_min=0)),
    ("oversized_group_class", [0, 0, 0, 1, 1, 1],
     ["a", "a", "a", "b", "c", "d"], 2,
     Requirements(test_min=0, test_max={0: 2})),
    ("samples_too_concentrated_in_groups", [0] * 6 + [1] * 2,
     ["a"] * 6 + ["b", "c"], 2,
     Requirements(test_min=0, min_fold_size=3)),
    ("divisibility_obstruction_size", [0, 1] * 3,
     ["a", "a", "b", "b", "c", "c"], 2,
     Requirements(test_min=0, min_fold_size=3, max_fold_size=3)),
    ("too_many_large_groups", [0] * 9,
     ["a"] * 3 + ["b"] * 3 + ["c"] * 3, 2,
     Requirements(test_min=0, max_fold_size=5)),
    ("too_many_large_groups_for_class", [0] * 9 + [1] * 3,
     ["a"] * 3 + ["b"] * 3 + ["c"] * 3 + ["d", "e", "f"], 2,
     Requirements(test_min=0, test_max={0: 5})),
])
def test_reason_codes_necessary_conditions(code, y, groups, k, req):
    assert code in _codes(certify(y, groups, k, req).reasons)


@pytest.mark.parametrize("code,assignment,req", [
    ("fold_out_of_range", [0, 1, 2, 1], Requirements(test_min=0)),
    ("fold_too_small", [0, 0, 0, 0],
     Requirements(test_min=1, max_fold_size=3)),
    ("fold_too_large", [0, 0, 0, 0],
     Requirements(test_min=1, max_fold_size=3)),
    ("class_below_minimum", [0, 0, 0, 0],
     Requirements(test_min=1, max_fold_size=3)),
    ("class_above_maximum", [0, 0, 1, 1],
     Requirements(test_min=0, test_max=1)),
])
def test_reason_codes_verify_assignment(code, assignment, req):
    violations = verify_assignment([0, 0, 1, 1], None, assignment, 2, req)
    assert code in _codes(violations)


def test_reason_codes_witness_budget_supplied_and_skip():
    cert = certify([0, 1, 2] * 6, None, 3, Requirements(test_min=1))
    assert "witness_found" in _codes(cert.reasons)
    cert = certify([0, 1, 2] * 4, None, 2, Requirements(test_min=2),
                   node_budget=1, heuristic_restarts=0)
    assert "search_budget_exhausted" in _codes(cert.reasons)
    diag = diagnose_split([0, 1, 0, 1], None, [0, 0, 1, 1], 2,
                          Requirements(test_min=1))
    assert "supplied_split_valid" in _codes(diag.certificate.reasons)
    cert = certify([0, 1, 2] * 1000, None, 2,
                   Requirements(test_min=1), heuristic_restarts=0)
    assert cert.verdict is Verdict.UNKNOWN
    assert "exact_search_skipped_large_instance" in _codes(cert.reasons)


def test_recursion_limit_restored_after_exact_search():
    import sys
    before = sys.getrecursionlimit()
    certify([0, 1, 2] * 20, None, 3, Requirements(test_min=2),
            heuristic_restarts=0, node_budget=10)
    assert sys.getrecursionlimit() == before


def test_contradictory_bounds_reason_text():
    cert = certify([0] * 4 + [1] * 4, None, 2,
                   Requirements(test_min=3, test_max=2))
    assert "per-fold bounds cannot both hold" in cert.reasons[0].message
    cert = certify([0] * 4 + [1] * 4, None, 2,
                   Requirements(test_min=0, train_min=9))
    assert "train minimum 9 exceeds the class total 4" in \
        cert.reasons[0].message


def test_diagnose_error_message_bounded_and_input_types():
    with pytest.raises(ValueError, match="100 non-integer") as exc:
        diagnose_split([0] * 100, None, [0.5] * 100, 2,
                       Requirements(test_min=0))
    assert len(str(exc.value)) < 300
    with pytest.raises(ValueError, match="metric must be a string"):
        Requirements.for_metric(None)
    np = pytest.importorskip("numpy")
    y, groups = expand([(1, 1), (1, 1)])
    assert certify(y, groups, 2, AUC,
                   time_budget=np.float32(5)).feasible


def test_time_budget_large_label_space_returns_unknown():
    import time as _time
    n = 300
    # Deterministic exhaustion: no heuristic, no search nodes.
    cert = certify(list(range(n)), None, n, Requirements(test_min=0),
                   heuristic_restarts=0, node_budget=0)
    assert cert.verdict is Verdict.UNKNOWN
    # Timing responsiveness: a real deadline returns promptly with
    # UNKNOWN or a verified FEASIBLE, never a wrong verdict.
    start = _time.monotonic()
    cert = certify(list(range(n)), None, n, Requirements(test_min=0),
                   time_budget=0.05)
    assert cert.verdict in (Verdict.UNKNOWN, Verdict.FEASIBLE)
    assert _time.monotonic() - start < 5


def test_seed_none_refused():
    """seed=None must not silently seed from OS entropy."""
    y = [0, 1] * 10
    groups = list(range(20))
    with pytest.raises(ValueError):
        certify(y, groups, 2, seed=None)
    with pytest.raises(ValueError):
        diagnose_split(y, groups, [0, 1] * 10, 2, seed=None)


def test_time_budget_float_cap():
    """The 10**18 cap applies to float budgets too."""
    with pytest.raises(ValueError):
        certify([0, 1] * 10, list(range(20)), 2, time_budget=1e300)


def test_bare_string_labels_refused():
    """A bare string is not silently split into character labels."""
    with pytest.raises(ValueError):
        certify("0101", None, 2)


def test_temporal_scalars_refused():
    """datetime64/timedelta64 labels and groups are refused by type.

    Equal temporal scalars in different units hashed differently in
    older NumPy versions, which split one group across folds while
    still verifying. The guard is by type name, so it holds on any
    NumPy version.
    """
    np = pytest.importorskip("numpy")
    a = np.datetime64("2026-01-01")
    b = np.datetime64("2026-01-01T00:00:00")
    req = Requirements.for_metric("roc_auc")
    with pytest.raises(ValueError, match="datetime64"):
        certify([0, 1, 0, 1], [a, a, b, b], 2, req)
    with pytest.raises(ValueError, match="datetime64"):
        certify([a, b, a, b], None, 2, req)
    with pytest.raises(ValueError, match="datetime64"):
        Requirements(test_min={b: 1})
    with pytest.raises(ValueError, match="timedelta64"):
        certify([0, 1], [np.timedelta64(1, "D")] * 2, 2, req)
    with pytest.raises(ValueError, match="datetime64"):
        Requirements.for_metric("sensitivity", pos_label=a)


def test_diagnose_bare_string_refused():
    """diagnose_split applies the same bare-string guard as certify."""
    req = Requirements.for_metric("roc_auc")
    with pytest.raises(ValueError):
        diagnose_split("0101", None, [0, 0, 1, 1], 2, req)
    with pytest.raises(ValueError):
        diagnose_split([0, 1, 0, 1], "aabb", [0, 0, 1, 1], 2, req)
    with pytest.raises(ValueError):
        diagnose_split(b"0101", None, [0, 0, 1, 1], 2, req)


def test_accuracy_preset_accepts_integer_like_one():
    """An __index__ object equal to 1 is the default, not an error."""
    class One:
        def __index__(self):
            return 1

    req = Requirements.for_metric("accuracy", min_per_class_test=One())
    assert req.test_min == 0
    with pytest.raises(ValueError):
        Requirements.for_metric("accuracy", min_per_class_test=2)


def test_int_subclass_bounds_canonicalized():
    """Int subclasses cannot smuggle overloaded arithmetic into bounds.

    On Python 3.9 operator.index returns the subclass itself, so a
    fixed-width subclass corrupted train-bound translation and
    capacity arithmetic, producing wrong definitive certificates.
    """
    class U8(int):
        def __rsub__(self, n):
            return (n - int(self)) % 256

        def __rmul__(self, n):
            return (n * int(self)) % 256

    req = Requirements(train_min=U8(3))
    assert type(req.train_min) is int
    assert certify([0, 0], None, 2, req).verdict is Verdict.INFEASIBLE
    assert diagnose_split([0, 0], None, [0, 1], 2, req).status == "IMPOSSIBLE"
    req2 = Requirements(test_min=0, test_max=U8(128))
    assert type(req2.test_max) is int
    y = [0] * 256
    assert certify(y, None, 2, req2).verdict is Verdict.FEASIBLE
    assert diagnose_split(y, None, [0, 1] * 128, 2, req2).status == "VALID"


def test_composite_temporal_identifier_refused():
    """A tuple group id containing a datetime64 scalar is refused."""
    np = pytest.importorskip("numpy")
    a = np.datetime64("2026-01-01")
    b = np.datetime64("2026-01-01T00:00:00")
    groups = [(1, a)] * 2 + [(1, b)] * 2
    with pytest.raises(ValueError, match="datetime64"):
        certify([0, 1, 0, 1], groups, 2)


def test_diagnose_unknown_stays_undecided():
    """An unresolved diagnosis is UNDECIDED, never upgraded."""
    d = diagnose_split([0, 0], None, [0, 0], 2,
                       heuristic_restarts=0, node_budget=0)
    assert d.status == "UNDECIDED"
    assert d.certificate.verdict is Verdict.UNKNOWN
    assert d.certificate.assignment is None
    assert d.violations


def test_numpy_bool_not_an_integer():
    """NumPy booleans are refused as bounds and fold indices."""
    np = pytest.importorskip("numpy")
    with pytest.raises(ValueError):
        Requirements(test_min=np.bool_(False))
    with pytest.raises(ValueError):
        diagnose_split([0, 0], None, np.array([False, True]), 2)


def test_mapping_and_set_inputs_refused():
    """Positional inputs must not be mappings or sets."""
    with pytest.raises(ValueError):
        diagnose_split([0, 0], None, {0: 0, 1: 0}, n_splits=2)
    with pytest.raises(ValueError):
        certify({0: 0, 1: 1}, None, 2)
    with pytest.raises(ValueError):
        certify([0, 1], {0, 1}, 2)


def test_node_budget_not_exceeded_in_report():
    """Reported search nodes never exceed the granted budget."""
    c = certify([0, 0], None, 2, heuristic_restarts=0, node_budget=0)
    assert c.verdict is Verdict.UNKNOWN
    assert c.search_nodes == 0
    c = certify([0, 0], None, 2, heuristic_restarts=0, node_budget=1)
    assert c.search_nodes <= 1


def test_composite_missing_values_refused():
    """Nested NaN and None inside composite ids are refused."""
    a = ("X", float("nan"))
    with pytest.raises(ValueError):
        certify([0, 1, 0, 1], [a, a, a, a], 2)
    with pytest.raises(ValueError):
        certify([0, 1], [("X", None)] * 2, 2)
    with pytest.raises(ValueError):
        Requirements(test_min={("X", float("nan")): 1})


def test_assignment_zero_dimensional_arrays_accepted():
    """Fold indices need not be hashable before integer conversion."""
    np = pytest.importorskip("numpy")
    a = [np.array(0), np.array(1)]
    assert verify_assignment([0, 0], None, a, 2,
                             Requirements(test_min=0)) == []
    d = diagnose_split([0, 0], None, a, 2, Requirements(test_min=0))
    assert d.status == "VALID"


def test_huge_integer_bound_refused_cleanly():
    """Bounds beyond 63 bits raise a clear error, not a format crash."""
    with pytest.raises(ValueError, match="too large"):
        Requirements(test_min=10**4500)


def test_masked_integer_scalars_refused():
    """Masked values are missing data, not hidden integers."""
    np = pytest.importorskip("numpy")
    x = np.ma.array(1, mask=True)
    assert verify_assignment([0, 0], None, [0, x], 2) != []
    with pytest.raises(ValueError):
        Requirements(test_min=x)
    assert verify_assignment([0, 0], None, [0, np.array(1)], 2,
                             Requirements(test_min=0)) == []


def test_huge_rational_time_budget_value_error():
    from fractions import Fraction
    with pytest.raises(ValueError, match="time_budget"):
        certify([0, 0], None, 2, time_budget=Fraction(10**400, 3))


def test_tiny_negative_rational_time_budget_refused():
    from fractions import Fraction
    with pytest.raises(ValueError, match="time_budget"):
        certify([0, 0], None, 2, time_budget=Fraction(-1, 10**400))
