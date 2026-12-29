"""Metric-aware cross-validation feasibility certificates.

The question answered here is not "did this splitter produce a bad fold?"
but "could any group-respecting split have satisfied the metric
requirements, or is the design itself impossible?".

Three verdicts are possible:

- ``FEASIBLE``: a witness assignment of every group to a test fold is
  returned and re-verified by a separate recount before the verdict is issued.
- ``INFEASIBLE``: a proof is returned, either a violated necessary
  condition with the arithmetic that violates it (checkable in linear
  time), or a record that an exact search with only sound pruning
  exhausted the assignment space under sound pruning and fold
  symmetry (reproducible by rerunning, not a short
  proof).
- ``UNKNOWN``: the search budget ran out. This is never upgraded to a
  definitive verdict. A failed heuristic search is not evidence of
  infeasibility, and this module never treats it as such.

Model. Groups are atomic: all samples sharing a group id land in the
same test fold, so no group appears in both train and test for any
fold. Every fold obeys the same integer bounds: per class ``c``,
``lo_c <= count in fold <= hi_c``, plus fold-size bounds. Train-side
requirements reduce to fold bounds because the train set of a fold is
the complement of its test fold: requiring at least ``t`` samples of
class ``c`` in every train fold is the same as requiring at most
``total_c - t`` in every test fold. All bounds are integers, so there
are no floating point tolerances anywhere in a certificate.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import numbers
import operator
import random
import sys
import time
from dataclasses import dataclass, field
from types import MappingProxyType
from enum import Enum
from typing import Any, Hashable, Mapping, Optional, Sequence

__all__ = [
    "Verdict",
    "Requirements",
    "Reason",
    "Certificate",
    "Diagnosis",
    "certify",
    "diagnose_split",
    "verify_assignment",
]

Bound = Any  # int, or a mapping from class label to int


class Verdict(str, Enum):
    """The three certificate verdicts. UNKNOWN is never definitive."""

    FEASIBLE = "FEASIBLE"
    INFEASIBLE = "INFEASIBLE"
    UNKNOWN = "UNKNOWN"


def _as_int(value: Any):
    """Return value as a Python int if it is integer-like, else None.

    Accepts objects implementing __index__ (for example numpy integer
    scalars, which are the common way fold indices arrive). Booleans
    are not integers for this API, including numpy bool_ scalars.
    """
    if isinstance(value, bool) or (
            type(value).__module__ == "numpy"
            and type(value).__name__ in {"bool", "bool_"}):
        return None
    # Masked integer scalars expose a hidden underlying value through
    # __index__; masked data is missing data, not an integer.
    mask = getattr(value, "mask", None)
    if mask is not None and mask is not False:
        try:
            if bool(mask):
                return None
        except Exception:
            pass
    try:
        # int.__int__ strips int subclasses: on Python 3.9
        # operator.index can return the subclass itself, whose
        # overloaded arithmetic would corrupt bound translation.
        return int.__int__(operator.index(value))
    except TypeError:
        return None


_MAX_INT_BITS = 63


def _check_int(name: str, value: Any, minimum: int = 0) -> int:
    ivalue = _as_int(value)
    if ivalue is None:
        raise ValueError(f"{name} must be an int, got {value!r}")
    if ivalue.bit_length() > _MAX_INT_BITS:
        raise ValueError(
            f"{name} is too large: bounds and budgets are limited "
            f"to {_MAX_INT_BITS} bits, got a {ivalue.bit_length()} "
            "bit integer")
    if ivalue < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {ivalue}")
    return ivalue


_TEMPORAL_SCALAR_TYPES = frozenset({"datetime64", "timedelta64"})


def _check_identity_value(value: Any, where: str) -> None:
    """Refuse values whose equality and hash can disagree.

    Labels and group ids are identified by dictionary lookup, so the
    contract is: equal values must hash equal, and equality must be
    an equivalence relation. NumPy datetime64 and timedelta64
    scalars broke that contract in older NumPy versions: equal
    values in different units hashed differently, so one group could
    be split across folds and still verify. They are refused by
    type name, with no NumPy dependency. Convert temporal labels
    and group ids to strings or integers first.
    """
    if isinstance(value, (tuple, frozenset)):
        for part in value:
            _check_identity_value(part, where)
        return
    if value is None:
        raise ValueError(
            f"{where} must not be None or missing-value sentinels, "
            "including inside composite identifiers; drop or "
            "relabel missing rows first")
    try:
        non_reflexive = bool(value != value)
    except Exception:
        non_reflexive = True
    if non_reflexive:
        raise ValueError(
            f"{where} must not be NaN or missing-value sentinels, "
            f"including inside composite identifiers, got {value!r}")
    if type(value).__name__ in _TEMPORAL_SCALAR_TYPES:
        raise ValueError(
            f"{where} must not be a {type(value).__name__} scalar: "
            "equal temporal scalars in different units have hashed "
            "differently in some NumPy versions, which breaks group "
            "and class identity; convert them to strings or "
            "integers first")


def _check_bound(name: str, value: Bound) -> Bound:
    if isinstance(value, Mapping):
        return MappingProxyType(
            {k: _check_int(f"{name}[{k!r}]", v) for k, v in value.items()})
    return _check_int(name, value)


@dataclass(frozen=True)
class Requirements:
    """Integer support and size constraints for cross-validation folds.

    Metric presets provide conservative support policies; certificates
    establish feasibility relative to the stated constraints.

    ``test_min`` / ``test_max`` / ``train_min`` / ``train_max`` are either
    a single int applied to every class or a mapping from class label to
    int (classes missing from a mapping get 0 for a minimum and no cap
    for a maximum). Size maxima may be ``None`` for no cap. Naming a
    class in any mapping bound introduces it into the class universe:
    scalar bounds then apply to it too, and a named class absent from
    the data with a positive minimum is infeasible, never dropped.
    ``min_classes`` is global: the number of distinct classes present
    in the data must reach it (the AUC preset sets 2). It is not a
    per-fold diversity requirement; per-fold presence is test_min.

    Defaults require at least one sample of every class in every test
    fold and a non-empty test fold: per-class test presence only. They
    do not by themselves make ROC AUC or balanced accuracy defined:
    a single-class dataset meets the defaults. For metric-specific
    policies, use Requirements.for_metric(...). The ROC AUC and
    balanced-accuracy presets additionally require at least two
    distinct classes globally, under the conservative policy that
    every class is present. All presets default to a training
    minimum of one sample per class, because a classifier cannot
    learn a class it never sees.
    """

    test_min: Bound = 1
    test_max: Optional[Bound] = None
    train_min: Bound = 0
    train_max: Optional[Bound] = None
    min_classes: int = 0
    min_fold_size: int = 1
    max_fold_size: Optional[int] = None
    min_train_size: int = 0
    max_train_size: Optional[int] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "test_min", _check_bound("test_min", self.test_min))
        object.__setattr__(self, "train_min", _check_bound("train_min", self.train_min))
        if self.test_max is not None:
            object.__setattr__(self, "test_max", _check_bound("test_max", self.test_max))
        if self.train_max is not None:
            object.__setattr__(self, "train_max", _check_bound("train_max", self.train_max))
        object.__setattr__(self, "min_classes", _check_int("min_classes", self.min_classes))
        object.__setattr__(self, "min_fold_size", _check_int("min_fold_size", self.min_fold_size))
        for bound in (self.test_min, self.test_max,
                      self.train_min, self.train_max):
            if isinstance(bound, Mapping):
                for key in bound:
                    _check_identity_value(key, "requirement class")
                    try:
                        bad_key = key is None or bool(key != key)
                    except Exception:
                        bad_key = True
                    if bad_key:
                        raise ValueError(
                            "requirement class must not be NaN or a "
                            "missing-value sentinel")
        object.__setattr__(self, "min_train_size", _check_int("min_train_size", self.min_train_size))
        if self.max_fold_size is not None:
            object.__setattr__(self, "max_fold_size", _check_int("max_fold_size", self.max_fold_size))
        if self.max_train_size is not None:
            object.__setattr__(self, "max_train_size", _check_int("max_train_size", self.max_train_size))

    def to_dict(self) -> dict:
        """Return a plain dict; mapping bounds become plain dicts.

        Requirements with a mapping bound are unhashable, since the
        bound is a mapping proxy; use to_dict for serialization.
        """
        out = {}
        for name, value in self.__dict__.items():
            out[name] = dict(value) if isinstance(value, Mapping) else value
        return out

    def __getstate__(self):
        state = dict(self.__dict__)
        for name in ("test_min", "test_max", "train_min", "train_max"):
            if isinstance(state.get(name), Mapping):
                state[name] = dict(state[name])
        return state

    def __setstate__(self, state):
        for name, value in state.items():
            if name in ("test_min", "test_max", "train_min", "train_max") \
                    and isinstance(value, Mapping):
                value = MappingProxyType(dict(value))
            object.__setattr__(self, name, value)

    @classmethod
    def for_metric(
        cls,
        metric: str,
        *,
        pos_label: Hashable = 1,
        neg_label: Hashable = 0,
        min_per_class_test: int = 1,
        min_per_class_train: int = 1,
    ) -> "Requirements":
        """Conservative definability requirements for a named metric.

        ``roc_auc`` and ``balanced_accuracy`` need every class present in
        each test fold (for multiclass one-vs-rest AUC this is the
        conservative reading; a macro AUC that silently drops absent
        classes is a different, weaker requirement the caller can state
        explicitly). ``sensitivity`` needs positives in each test fold,
        ``specificity`` needs negatives, ``accuracy`` needs a non-empty
        test fold. Unknown metrics raise rather than guess.
        """
        min_per_class_test = _check_int(
            "min_per_class_test", min_per_class_test)
        min_per_class_train = _check_int(
            "min_per_class_train", min_per_class_train)
        _check_identity_value(pos_label, "pos_label")
        _check_identity_value(neg_label, "neg_label")
        if not isinstance(metric, str):
            raise ValueError(
                f"metric must be a string, got {type(metric).__name__}")
        name = metric.strip().lower().replace("-", "_").replace(" ", "_")
        if name != "accuracy" and min_per_class_test < 1:
            raise ValueError(
                "min_per_class_test must be >= 1, got "
                f"{min_per_class_test}")
        if name in ("roc_auc", "auc", "balanced_accuracy"):
            return cls(
                test_min=min_per_class_test,
                train_min=min_per_class_train,
                min_classes=2,
            )
        if name in ("sensitivity", "recall", "tpr"):
            return cls(
                test_min={pos_label: min_per_class_test},
                train_min=min_per_class_train,
            )
        if name in ("specificity", "tnr"):
            return cls(
                test_min={neg_label: min_per_class_test},
                train_min=min_per_class_train,
            )
        if name == "accuracy":
            if min_per_class_test != 1:
                raise ValueError(
                    "accuracy preset has no per-class test minimum; "
                    "min_per_class_test does not apply")
            return cls(test_min=0, train_min=min_per_class_train)
        raise ValueError(
            f"unknown metric preset {metric!r}; state Requirements explicitly"
        )


@dataclass(frozen=True)
class Reason:
    """One machine-readable ground for a verdict, with its arithmetic."""

    code: str
    message: str
    details: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Return a JSON-ready dict form of this record."""
        return {
            "code": self.code,
            "message": self.message,
            "details": {str(k): v for k, v in self.details.items()},
        }


@dataclass(frozen=True)
class Certificate:
    """A feasibility verdict with its witness or its reasons.

    The dataclass is frozen, but nested mappings are plain dicts:
    immutability is shallow. The positional ``assignment`` tuple is
    the authoritative witness; re-run ``verify_assignment`` if a
    certificate has passed through untrusted hands.
    """

    verdict: Verdict
    n_splits: int
    classes: tuple
    # Fold index per sample, in input order. Only for FEASIBLE.
    assignment: Optional[tuple]
    # Fold index per group id. Only for FEASIBLE.
    group_assignment: Optional[Mapping]
    # Per fold: {"size": int, "counts": {class: int}, "train_counts": {...}}
    fold_counts: tuple
    reasons: tuple
    method: str  # necessary_condition | constructive | heuristic |
    # exact_search | budget | supplied_split
    search_nodes: int
    fingerprint: str
    group_ids: tuple = ()

    @property
    def feasible(self) -> bool:
        """True only when the verdict is FEASIBLE."""
        return self.verdict is Verdict.FEASIBLE

    def to_dict(self) -> dict:
        """Return a JSON-ready dict form of this record."""
        # Indexed records, never str(label) keys: distinct labels such
        # as 1 and "1" must not collide in the exported certificate.
        # Label identity is carried as repr plus type name; the
        # assignment itself is positional and exact.
        return {
            "verdict": self.verdict.value,
            "n_splits": self.n_splits,
            "classes": [
                {"index": i, "label": repr(c),
                 "label_type": type(c).__name__}
                for i, c in enumerate(self.classes)
            ],
            "assignment": list(self.assignment) if self.assignment else None,
            "group_assignment": (
                [
                    {"group_index": i, "group": repr(g),
                     "group_type": type(g).__name__,
                     "fold": self.group_assignment[g]}
                    for i, g in enumerate(self.group_ids)
                ]
                if self.group_assignment
                else None
            ),
            "fold_counts": [
                {
                    "size": fc["size"],
                    "counts": [
                        {"class_index": i, "count": fc["counts"][c]}
                        for i, c in enumerate(self.classes)
                    ],
                    "train_counts": [
                        {"class_index": i, "count": fc["train_counts"][c]}
                        for i, c in enumerate(self.classes)
                    ],
                }
                for fc in self.fold_counts
            ],
            "reasons": [r.to_dict() for r in self.reasons],
            "method": self.method,
            "search_nodes": self.search_nodes,
            "fingerprint": self.fingerprint,
        }

    def summary(self) -> str:
        """Return a short human-readable summary."""
        lines = [f"{self.verdict.value} (method: {self.method}, "
                 f"search nodes: {self.search_nodes})",
                 f"  fingerprint: {self.fingerprint}"]
        for reason in self.reasons:
            lines.append(f"  [{reason.code}] {reason.message}")
        return "\n".join(lines)


@dataclass(frozen=True)
class Diagnosis:
    """Verdict on a supplied split: valid, repairable, impossible, undecided."""

    status: str  # VALID | REPAIRABLE | IMPOSSIBLE | UNDECIDED
    violations: tuple  # tuple[Reason, ...] found in the supplied split
    certificate: Certificate

    def to_dict(self) -> dict:
        """Return a JSON-ready dict form of this record."""
        return {
            "status": self.status,
            "violations": [v.to_dict() for v in self.violations],
            "certificate": self.certificate.to_dict(),
        }

    def summary(self) -> str:
        """Return a short human-readable summary."""
        lines = [self.status]
        for v in self.violations:
            lines.append(f"  [{v.code}] {v.message}")
        lines.append(self.certificate.summary())
        return "\n".join(lines)


# --------------------------------------------------------------------------
# Input normalisation
# --------------------------------------------------------------------------

def _validate_assignment(values) -> list:
    """Positional container check for fold indices.

    Fold indices need not be hashable before integer conversion:
    zero-dimensional integer arrays implement __index__ and are
    accepted. Container shape is still enforced.
    """
    if isinstance(values, (Mapping, set, frozenset)):
        raise ValueError(
            "assignment must be a positional sequence, not a "
            f"{type(values).__name__}; a mapping would be read as "
            "its keys and a set has no sample order")
    if isinstance(values, (str, bytes, bytearray)):
        raise ValueError(
            "assignment must be a sequence of fold indices, not a "
            f"bare {type(values).__name__}")
    return list(values)


def _validate_labels(values: Sequence, name: str) -> list:
    if isinstance(values, (Mapping, set, frozenset)):
        raise ValueError(
            f"{name} must be a positional sequence, not a "
            f"{type(values).__name__}; a mapping would be read as its "
            "keys and a set has no sample order")
    if isinstance(values, (str, bytes, bytearray)):
        raise ValueError(
            f"{name} must be a sequence of labels, not a bare "
            f"{type(values).__name__}; wrap labels in a list")
    out = list(values)
    for v in out:
        _check_identity_value(v, f"{name} values")
        if v is None:
            raise ValueError(
                f"{name} values must not be None or missing-value "
                "sentinels; drop or relabel missing rows first")
        try:
            hash(v)
        except TypeError:
            raise ValueError(f"{name} values must be hashable, got {v!r}") from None
        try:
            non_reflexive = bool(v != v)
        except Exception:
            non_reflexive = True
        if non_reflexive:
            raise ValueError(
                f"{name} values must not be NaN or missing-value "
                f"sentinels, got {v!r}")
    return out


class _Problem:
    """Normalised instance: atomic groups with per-class count vectors."""

    def __init__(self, y, groups, n_splits, requirements):
        k = _as_int(n_splits)
        if k is None or k < 2:
            raise ValueError(f"n_splits must be an int >= 2, got {n_splits!r}")
        if k > 100_000:
            raise ValueError(
                f"n_splits={k} exceeds the supported limit of 100000 folds")
        self.k = k
        self.req = requirements
        self.y = _validate_labels(y, "y")
        if not self.y:
            raise ValueError("y must be non-empty")
        self.n = len(self.y)
        if groups is None:
            self.groups = list(range(self.n))
        else:
            self.groups = _validate_labels(groups, "groups")
            if len(self.groups) != self.n:
                raise ValueError(
                    f"groups has length {len(self.groups)}, y has length {self.n}"
                )
        # Deterministic class order that works for mixed label types.
        named = set()
        for bound in (requirements.test_min, requirements.test_max,
                      requirements.train_min, requirements.train_max):
            if isinstance(bound, Mapping):
                named.update(bound.keys())
        self.present_classes = set(self.y)
        self.classes = tuple(sorted(set(self.y) | named,
                                    key=lambda c: (str(type(c)), repr(c))))
        self.class_index = {c: i for i, c in enumerate(self.classes)}
        self.n_classes = len(self.classes)
        self.totals = [0] * self.n_classes
        for label in self.y:
            self.totals[self.class_index[label]] += 1

        # Memory guard first, before any dense group-by-class table
        # exists: distinct counts are linear in the input, so a
        # near-unique label space is refused instead of allocating a
        # quadratic table and only then noticing.
        n_groups_bound = len(set(self.groups))
        if n_groups_bound * self.n_classes > 25_000_000:
            raise ValueError(
                f"{n_groups_bound} groups x {self.n_classes} classes "
                f"exceeds the dense-representation limit of 25M cells; "
                f"foldcert targets classification label spaces, not "
                f"near-unique labels")
        if self.k * self.n_classes > 25_000_000:
            raise ValueError(
                f"{self.k} folds x {self.n_classes} classes exceeds "
                f"the dense-representation limit of 25M cells")

        # Groups in first-appearance order, each a count vector.
        self.group_ids: list = []
        self.group_counts: list = []  # list[tuple[int, ...]]
        self.group_sizes: list = []
        pos_of_group = {}
        sample_group_pos = []
        for label, g in zip(self.y, self.groups):
            pos = pos_of_group.get(g)
            if pos is None:
                pos = len(self.group_ids)
                pos_of_group[g] = pos
                self.group_ids.append(g)
                self.group_counts.append([0] * self.n_classes)
                self.group_sizes.append(0)
            self.group_counts[pos][self.class_index[label]] += 1
            self.group_sizes[pos] += 1
            sample_group_pos.append(pos)
        self.sample_group_pos = sample_group_pos
        self.group_counts = [tuple(c) for c in self.group_counts]
        self.n_groups = len(self.group_ids)

        self.lo, self.hi, self.lo_size, self.hi_size = self._fold_bounds()

    def _bound_for(self, bound: Bound, cls, default):
        if bound is None:
            return default
        if isinstance(bound, Mapping):
            return bound.get(cls, default)
        return bound

    def _fold_bounds(self):
        req, n = self.req, self.n
        lo, hi = [], []
        for ci, cls in enumerate(self.classes):
            total = self.totals[ci]
            test_min = self._bound_for(req.test_min, cls, 0)
            train_max = self._bound_for(req.train_max, cls, None)
            test_max = self._bound_for(req.test_max, cls, None)
            train_min = self._bound_for(req.train_min, cls, 0)
            lo_c = test_min
            if train_max is not None:
                lo_c = max(lo_c, total - train_max)
            hi_c = total - train_min
            if test_max is not None:
                hi_c = min(hi_c, test_max)
            lo.append(lo_c)
            hi.append(hi_c)
        lo_size = req.min_fold_size
        if req.max_train_size is not None:
            lo_size = max(lo_size, n - req.max_train_size)
        hi_size = n - req.min_train_size
        if req.max_fold_size is not None:
            hi_size = min(hi_size, req.max_fold_size)
        return tuple(lo), tuple(hi), lo_size, hi_size

    def fingerprint(self) -> str:
        payload = {
            "y": [repr(v) for v in self.y],
            "groups": [repr(v) for v in self.groups],
            "k": self.k,
            "lo": self.lo,
            "hi": self.hi,
            "lo_size": self.lo_size,
            "hi_size": self.hi_size,
            "min_classes": self.req.min_classes,
            "classes": [repr(c) for c in self.classes],
            "present_classes": sorted(repr(c) for c in self.present_classes),
        }
        blob = json.dumps(payload, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()

    def fold_counts_for(self, group_fold: Sequence[int]) -> tuple:
        counts = [[0] * self.n_classes for _ in range(self.k)]
        sizes = [0] * self.k
        for pos, fold in enumerate(group_fold):
            sizes[fold] += self.group_sizes[pos]
            for ci in range(self.n_classes):
                counts[fold][ci] += self.group_counts[pos][ci]
        return tuple(
            {
                "size": sizes[f],
                "counts": {self.classes[ci]: counts[f][ci]
                           for ci in range(self.n_classes)},
                "train_counts": {
                    self.classes[ci]: self.totals[ci] - counts[f][ci]
                    for ci in range(self.n_classes)
                },
            }
            for f in range(self.k)
        )


# --------------------------------------------------------------------------
# Verification recount (deliberately simple; shares bound translation)
# --------------------------------------------------------------------------

def verify_assignment(y, groups, assignment, n_splits, requirements=None) -> list:
    """Return the list of violations in a per-sample fold assignment.

    An empty list means the assignment is a valid witness: every sample
    assigned to a fold in range, no group split across folds, and every
    fold and train complement inside the requirement bounds. This is the
    check a FEASIBLE certificate must pass before it is issued, and the
    check a reader can run on any witness without trusting the solver.
    """
    req = requirements if requirements is not None else Requirements()
    prob = _Problem(y, groups, n_splits, req)
    assignment = _validate_assignment(assignment)
    violations: list = []
    if len(assignment) != prob.n:
        return [Reason("wrong_length",
                       f"assignment has length {len(assignment)}, "
                       f"expected {prob.n}")]
    if len(prob.present_classes) < req.min_classes:
        violations.append(Reason(
            "too_few_classes",
            f"data contains {len(prob.present_classes)} class(es) but "
            f"the requirement needs at least {req.min_classes} distinct "
            f"classes present",
            {"present": len(prob.present_classes),
             "min_classes": req.min_classes}))
    normalized = []
    for i, f in enumerate(assignment):
        fi = _as_int(f)
        if fi is None or not 0 <= fi < prob.k:
            violations.append(Reason(
                "fold_out_of_range",
                f"sample {i} assigned to fold {f!r}, expected 0..{prob.k - 1}"))
            normalized.append(0)
        else:
            normalized.append(fi)
    if any(v.code == "fold_out_of_range" for v in violations):
        return violations
    assignment = normalized
    folds_of_group: dict = {}
    for g, f in zip(prob.groups, assignment):
        folds_of_group.setdefault(g, set()).add(f)
    for g, folds in folds_of_group.items():
        if len(folds) > 1:
            violations.append(Reason(
                "group_split_across_folds",
                f"group {g!r} appears in folds {sorted(folds)}",
                {"group": repr(g), "folds": sorted(folds)}))
    counts = [[0] * prob.n_classes for _ in range(prob.k)]
    sizes = [0] * prob.k
    for label, f in zip(prob.y, assignment):
        counts[f][prob.class_index[label]] += 1
        sizes[f] += 1
    for f in range(prob.k):
        if sizes[f] < prob.lo_size:
            violations.append(Reason(
                "fold_too_small",
                f"fold {f} has size {sizes[f]}, minimum is {prob.lo_size}",
                {"fold": f, "size": sizes[f], "minimum": prob.lo_size}))
        if sizes[f] > prob.hi_size:
            violations.append(Reason(
                "fold_too_large",
                f"fold {f} has size {sizes[f]}, maximum is {prob.hi_size}",
                {"fold": f, "size": sizes[f], "maximum": prob.hi_size}))
        for ci, cls in enumerate(prob.classes):
            if counts[f][ci] < prob.lo[ci]:
                violations.append(Reason(
                    "class_below_minimum",
                    f"fold {f} has {counts[f][ci]} samples of class "
                    f"{cls!r}, minimum is {prob.lo[ci]}",
                    {"fold": f, "class": repr(cls),
                     "count": counts[f][ci], "minimum": prob.lo[ci]}))
            if counts[f][ci] > prob.hi[ci]:
                violations.append(Reason(
                    "class_above_maximum",
                    f"fold {f} has {counts[f][ci]} samples of class "
                    f"{cls!r}, maximum is {prob.hi[ci]} "
                    f"(train minimum or test maximum binds)",
                    {"fold": f, "class": repr(cls),
                     "count": counts[f][ci], "maximum": prob.hi[ci]}))
    return violations


# --------------------------------------------------------------------------
# Necessary conditions: each is a sound, linear-time infeasibility proof
# --------------------------------------------------------------------------

def _necessary_condition_violations(prob: _Problem) -> list:
    k = prob.k
    reasons: list = []
    if len(prob.present_classes) < prob.req.min_classes:
        reasons.append(Reason(
            "too_few_classes",
            f"data contains {len(prob.present_classes)} class(es) but "
            f"the requirement needs at least {prob.req.min_classes} "
            f"distinct classes present; no split can create a class",
            {"present": len(prob.present_classes),
             "min_classes": prob.req.min_classes}))
        return reasons

    for ci, cls in enumerate(prob.classes):
        if prob.lo[ci] > prob.hi[ci]:
            train_min = prob._bound_for(prob.req.train_min, cls, 0)
            if train_min > prob.totals[ci]:
                detail = (f"train minimum {train_min} exceeds the class "
                          f"total {prob.totals[ci]}")
            else:
                detail = "the per-fold bounds cannot both hold"
            reasons.append(Reason(
                "contradictory_class_bounds",
                f"class {cls!r}: every fold needs at least {prob.lo[ci]} "
                f"but at most {prob.hi[ci]} (total {prob.totals[ci]}); "
                f"{detail}",
                {"class": repr(cls), "lo": prob.lo[ci], "hi": prob.hi[ci],
                 "total": prob.totals[ci]}))
    if prob.lo_size > prob.hi_size:
        reasons.append(Reason(
            "contradictory_size_bounds",
            f"every fold needs size at least {prob.lo_size} but at most "
            f"{prob.hi_size} (n={prob.n})",
            {"lo_size": prob.lo_size, "hi_size": prob.hi_size, "n": prob.n}))
    if reasons:
        return reasons

    # Totals: k folds each inside [lo, hi] must sum to the total.
    for ci, cls in enumerate(prob.classes):
        total = prob.totals[ci]
        if total < k * prob.lo[ci]:
            reasons.append(Reason(
                "insufficient_class_total",
                f"class {cls!r} has {total} samples but {k} folds each "
                f"need at least {prob.lo[ci]} (needs {k * prob.lo[ci]})",
                {"class": repr(cls), "total": total, "k": k,
                 "lo": prob.lo[ci]}))
        if total > k * prob.hi[ci]:
            reasons.append(Reason(
                "excess_class_total",
                f"class {cls!r} has {total} samples but {k} folds can "
                f"hold at most {prob.hi[ci]} each (capacity "
                f"{k * prob.hi[ci]})",
                {"class": repr(cls), "total": total, "k": k,
                 "hi": prob.hi[ci]}))
    if prob.n < k * prob.lo_size:
        reasons.append(Reason(
            "insufficient_samples",
            f"{prob.n} samples but {k} folds each need size at least "
            f"{prob.lo_size} (needs {k * prob.lo_size})",
            {"n": prob.n, "k": k, "lo_size": prob.lo_size}))
    if prob.n > k * prob.hi_size:
        reasons.append(Reason(
            "excess_samples",
            f"{prob.n} samples but {k} folds can hold at most "
            f"{prob.hi_size} each (capacity {k * prob.hi_size})",
            {"n": prob.n, "k": k, "hi_size": prob.hi_size}))

    # Non-empty folds need distinct groups.
    if prob.lo_size > 0 and prob.n_groups < k:
        reasons.append(Reason(
            "too_few_groups",
            f"{prob.n_groups} groups but {k} non-empty folds each need a "
            f"distinct group, since groups are atomic",
            {"n_groups": prob.n_groups, "k": k}))

    # Oversized groups fit in no fold.
    for pos in range(prob.n_groups):
        if prob.group_sizes[pos] > prob.hi_size:
            reasons.append(Reason(
                "oversized_group",
                f"group {prob.group_ids[pos]!r} has size "
                f"{prob.group_sizes[pos]}, above the maximum fold size "
                f"{prob.hi_size}; it fits in no fold",
                {"group": repr(prob.group_ids[pos]),
                 "size": prob.group_sizes[pos], "hi_size": prob.hi_size}))
        for ci, cls in enumerate(prob.classes):
            if prob.group_counts[pos][ci] > prob.hi[ci]:
                reasons.append(Reason(
                    "oversized_group_class",
                    f"group {prob.group_ids[pos]!r} has "
                    f"{prob.group_counts[pos][ci]} samples of class "
                    f"{cls!r}, above the per-fold maximum {prob.hi[ci]}; "
                    f"it fits in no fold",
                    {"group": repr(prob.group_ids[pos]),
                     "class": repr(cls),
                     "count": prob.group_counts[pos][ci],
                     "hi": prob.hi[ci]}))

    # Capped-contribution bound. A group lands in one fold, so toward
    # that fold's minimum of lo for a class it can usefully contribute
    # at most lo. Summed over groups, capped contributions must cover
    # k * lo. This subsumes "fewer than k groups contain the class"
    # (the lo = 1 case) and catches concentrated classes in general.
    for ci, cls in enumerate(prob.classes):
        lo = prob.lo[ci]
        if lo > 0:
            capped = sum(min(prob.group_counts[p][ci], lo)
                         for p in range(prob.n_groups))
            bearing = sum(1 for p in range(prob.n_groups)
                          if prob.group_counts[p][ci] > 0)
            if capped < k * lo:
                reasons.append(Reason(
                    "class_too_concentrated_in_groups",
                    f"class {cls!r} sits in {bearing} "
                    f"group{'s' if bearing != 1 else ''}; counting at "
                    f"most {lo} useful sample{'s' if lo != 1 else ''} "
                    f"per group (a group lands "
                    f"in one fold) gives {capped}, but {k} folds each "
                    f"need {lo} (needs {k * lo})",
                    {"class": repr(cls), "bearing_groups": bearing,
                     "capped_contribution": capped, "k": k, "lo": lo}))
    if prob.lo_size > 0:
        capped = sum(min(s, prob.lo_size) for s in prob.group_sizes)
        if capped < k * prob.lo_size:
            reasons.append(Reason(
                "samples_too_concentrated_in_groups",
                f"counting at most {prob.lo_size} useful samples per "
                f"group gives {capped}, but {k} folds each need size "
                f"{prob.lo_size} (needs {k * prob.lo_size})",
                {"capped_contribution": capped, "k": k,
                 "lo_size": prob.lo_size}))

    # Divisibility obstruction: a fold count for a class is a sum of
    # whole group counts, so it is a multiple of their gcd. If the
    # allowed interval contains no such multiple, no fold can comply.
    # The parity case (all group counts even, odd requirement) is the
    # simplest instance.
    for ci, cls in enumerate(prob.classes):
        g = 0
        for pos in range(prob.n_groups):
            g = math.gcd(g, prob.group_counts[pos][ci])
        if g > 1:
            # A single fold count also lies in the interval implied by
            # the other k-1 folds: total minus their extremes.
            eff_lo = max(prob.lo[ci],
                         prob.totals[ci] - (k - 1) * prob.hi[ci])
            eff_hi = min(prob.hi[ci],
                         prob.totals[ci] - (k - 1) * prob.lo[ci])
            first = -(-eff_lo // g) * g
            if eff_lo <= eff_hi and first > eff_hi:
                reasons.append(Reason(
                    "divisibility_obstruction",
                    f"every group count for class {cls!r} is a multiple "
                    f"of {g}, so every fold count is too, but the "
                    f"effective allowed interval [{eff_lo}, {eff_hi}] "
                    f"(per-fold bounds plus the other folds' bounds) "
                    f"contains no multiple of {g}",
                    {"class": repr(cls), "gcd": g,
                     "lo": eff_lo, "hi": eff_hi}))
    g = 0
    for size in prob.group_sizes:
        g = math.gcd(g, size)
    if g > 1:
        eff_lo = max(prob.lo_size, prob.n - (k - 1) * prob.hi_size)
        eff_hi = min(prob.hi_size, prob.n - (k - 1) * prob.lo_size)
        first = -(-eff_lo // g) * g
        if eff_lo <= eff_hi and first > eff_hi:
            reasons.append(Reason(
                "divisibility_obstruction_size",
                f"every group size is a multiple of {g}, so every fold "
                f"size is too, but the effective allowed interval "
                f"[{eff_lo}, {eff_hi}] contains no multiple of {g}",
                {"gcd": g, "lo_size": eff_lo, "hi_size": eff_hi}))

    # Pairwise-exclusion bound: two groups each holding more than half
    # a fold's capacity for a class (or size) cannot share a fold, so
    # there can be at most k of them.
    for ci, cls in enumerate(prob.classes):
        hi = prob.hi[ci]
        big = sum(1 for p in range(prob.n_groups)
                  if 2 * prob.group_counts[p][ci] > hi)
        if big > k:
            reasons.append(Reason(
                "too_many_large_groups_for_class",
                f"{big} groups each hold more than half the per-fold "
                f"maximum {hi} for class {cls!r}; no two can share a "
                f"fold, so {k} folds cannot place them all",
                {"class": repr(cls), "big_groups": big, "k": k, "hi": hi}))
    big = sum(1 for s in prob.group_sizes if 2 * s > prob.hi_size)
    if big > k:
        reasons.append(Reason(
            "too_many_large_groups",
            f"{big} groups each exceed half the maximum fold size "
            f"{prob.hi_size}; no two can share a fold, so {k} folds "
            f"cannot place them all",
            {"big_groups": big, "k": k, "hi_size": prob.hi_size}))

    return reasons


# --------------------------------------------------------------------------
# Binary presence construction (exact fast path for the common case)
# --------------------------------------------------------------------------

def _binary_presence_witness(prob: _Problem):
    """Constructive witness for binary presence requirements, or None.

    When the only requirements are at least one sample of each of two
    classes in every test fold (train minima at most 1, no binding
    maxima or size caps), feasibility is exactly: at least k groups
    bear class 0 and at least k groups bear class 1. Necessity is the
    capped-contribution bound at lo=1. Sufficiency is constructive:
    mixed groups seed distinct folds, remaining folds get one
    single-class group of each kind (the support counts guarantee
    enough of each), leftovers go anywhere. Each train complement
    then contains another fold holding both classes. Returns None
    when the instance is outside this shape or support is short (the
    necessary conditions will already have proved infeasibility in
    the short-support case).
    """
    if len(prob.present_classes) != 2 or prob.n_classes != 2:
        return None
    if prob.lo != (1, 1):
        return None
    if prob.hi[0] < prob.totals[0] - 1 or prob.hi[1] < prob.totals[1] - 1:
        return None
    if prob.lo_size > 2 or prob.hi_size < prob.n:
        return None
    k = prob.k
    mixed, only0, only1 = [], [], []
    for pos in range(prob.n_groups):
        a, b = prob.group_counts[pos]
        if a and b:
            mixed.append(pos)
        elif a:
            only0.append(pos)
        else:
            only1.append(pos)
    if len(mixed) + len(only0) < k or len(mixed) + len(only1) < k:
        return None
    group_fold = [-1] * prob.n_groups
    seeded = min(len(mixed), k)
    for f in range(seeded):
        group_fold[mixed[f]] = f
    rest = list(range(seeded, k))
    if len(only0) < len(rest) or len(only1) < len(rest):
        return None
    for i, f in enumerate(rest):
        group_fold[only0[i]] = f
        group_fold[only1[i]] = f
    for pos in range(prob.n_groups):
        if group_fold[pos] < 0:
            group_fold[pos] = 0
    return group_fold


# --------------------------------------------------------------------------
# Heuristic witness search (can only ever prove FEASIBLE, by exhibiting one)
# --------------------------------------------------------------------------

def _fold_penalty(prob: _Problem, counts, sizes, f: int) -> int:
    pen = 0
    if sizes[f] < prob.lo_size:
        pen += prob.lo_size - sizes[f]
    elif sizes[f] > prob.hi_size:
        pen += sizes[f] - prob.hi_size
    for ci in range(prob.n_classes):
        c = counts[f][ci]
        if c < prob.lo[ci]:
            pen += prob.lo[ci] - c
        elif c > prob.hi[ci]:
            pen += c - prob.hi[ci]
    return pen


def _penalty(prob: _Problem, counts, sizes, deadline=None) -> int:
    pen = 0
    for f in range(prob.k):
        if deadline is not None and f % 64 == 0 \
                and time.monotonic() > deadline:
            raise _BudgetExhausted(0)
        pen += _fold_penalty(prob, counts, sizes, f)
    return pen


def _heuristic_witness(prob: _Problem, restarts: int, seed: int,
                       deadline: float):
    """Greedy plus local search. Returns group_fold list or None.

    Failure here means nothing about feasibility; the caller must not
    read it as infeasibility.
    """
    if restarts <= 0 or time.monotonic() > deadline:
        return None
    rng = random.Random(seed)
    order_base = sorted(range(prob.n_groups),
                        key=lambda p: (-prob.group_sizes[p], p))
    for restart in range(restarts):
        if time.monotonic() > deadline:
            return None
        order = list(order_base)
        if restart:
            # Shuffle within a sliding window so large groups stay early.
            window = max(2, prob.n_groups // 8)
            for i in range(0, len(order), window):
                chunk = order[i:i + window]
                rng.shuffle(chunk)
                order[i:i + window] = chunk
        counts = [[0] * prob.n_classes for _ in range(prob.k)]
        sizes = [0] * prob.k
        group_fold = [-1] * prob.n_groups
        for pos in order:
            if time.monotonic() > deadline:
                return None
            best_fold, best_key = 0, None
            folds = list(range(prob.k))
            if restart:
                rng.shuffle(folds)
            for f in folds:
                if time.monotonic() > deadline:
                    return None
                before = _fold_penalty(prob, counts, sizes, f)
                for ci in range(prob.n_classes):
                    counts[f][ci] += prob.group_counts[pos][ci]
                sizes[f] += prob.group_sizes[pos]
                key = (_fold_penalty(prob, counts, sizes, f) - before,
                       sizes[f])
                for ci in range(prob.n_classes):
                    counts[f][ci] -= prob.group_counts[pos][ci]
                sizes[f] -= prob.group_sizes[pos]
                if best_key is None or key < best_key:
                    best_key, best_fold = key, f
            group_fold[pos] = best_fold
            for ci in range(prob.n_classes):
                counts[best_fold][ci] += prob.group_counts[pos][ci]
            sizes[best_fold] += prob.group_sizes[pos]
        try:
            pen = _penalty(prob, counts, sizes, deadline)
        except _BudgetExhausted:
            return None
        # Hill climbing: single-group moves, then swaps if stuck.
        improved = True
        rounds = 0
        while pen > 0 and improved and rounds < 200:
            if time.monotonic() > deadline:
                return None
            improved = False
            rounds += 1
            for pos in order:
                if time.monotonic() > deadline:
                    return None
                cur = group_fold[pos]
                for f in range(prob.k):
                    if time.monotonic() > deadline:
                        return None
                    if f == cur:
                        continue
                    before = (_fold_penalty(prob, counts, sizes, cur)
                              + _fold_penalty(prob, counts, sizes, f))
                    for ci in range(prob.n_classes):
                        counts[cur][ci] -= prob.group_counts[pos][ci]
                        counts[f][ci] += prob.group_counts[pos][ci]
                    sizes[cur] -= prob.group_sizes[pos]
                    sizes[f] += prob.group_sizes[pos]
                    new_pen = pen - before + (
                        _fold_penalty(prob, counts, sizes, cur)
                        + _fold_penalty(prob, counts, sizes, f))
                    if new_pen < pen:
                        pen, group_fold[pos], cur = new_pen, f, f
                        improved = True
                        if pen == 0:
                            break
                    else:
                        for ci in range(prob.n_classes):
                            counts[f][ci] -= prob.group_counts[pos][ci]
                            counts[cur][ci] += prob.group_counts[pos][ci]
                        sizes[f] -= prob.group_sizes[pos]
                        sizes[cur] += prob.group_sizes[pos]
                if pen == 0:
                    break
            if pen > 0 and not improved and prob.n_groups <= 400:
                # One swap pass to escape move-local optima.
                for swap_i, (a, b) in enumerate(
                        itertools.combinations(order, 2)):
                    if time.monotonic() > deadline:
                        return None
                    fa, fb = group_fold[a], group_fold[b]
                    if fa == fb:
                        continue
                    before = (_fold_penalty(prob, counts, sizes, fa)
                              + _fold_penalty(prob, counts, sizes, fb))
                    for ci in range(prob.n_classes):
                        counts[fa][ci] += (prob.group_counts[b][ci]
                                            - prob.group_counts[a][ci])
                        counts[fb][ci] += (prob.group_counts[a][ci]
                                            - prob.group_counts[b][ci])
                    sizes[fa] += prob.group_sizes[b] - prob.group_sizes[a]
                    sizes[fb] += prob.group_sizes[a] - prob.group_sizes[b]
                    new_pen = pen - before + (
                        _fold_penalty(prob, counts, sizes, fa)
                        + _fold_penalty(prob, counts, sizes, fb))
                    if new_pen < pen:
                        pen = new_pen
                        group_fold[a], group_fold[b] = fb, fa
                        improved = True
                        break
                    for ci in range(prob.n_classes):
                        counts[fa][ci] -= (prob.group_counts[b][ci]
                                            - prob.group_counts[a][ci])
                        counts[fb][ci] -= (prob.group_counts[a][ci]
                                            - prob.group_counts[b][ci])
                    sizes[fa] -= prob.group_sizes[b] - prob.group_sizes[a]
                    sizes[fb] -= prob.group_sizes[a] - prob.group_sizes[b]
        if pen == 0:
            return group_fold
    return None


# --------------------------------------------------------------------------
# Exact search: backtracking with sound pruning only
# --------------------------------------------------------------------------

class _BudgetExhausted(Exception):
    def __init__(self, nodes=0):
        super().__init__("search budget exhausted")
        self.nodes = nodes


def _exact_search(prob: _Problem, node_budget: int, deadline: float):
    """Return (group_fold or None, nodes). Raises _BudgetExhausted.

    Pruning rules, each sound (never discards a feasible completion):
    capacity (a fold over its maximum can never come back), aggregate
    deficit vs remaining totals, capped contribution of remaining
    groups toward outstanding deficits, aggregate remaining capacity,
    and fold symmetry (folds with identical current count vectors are
    interchangeable, since every fold obeys the same bounds; only the
    first empty fold is tried). Exhausting this search therefore
    proves infeasibility.
    """
    if time.monotonic() > deadline:
        raise _BudgetExhausted(0)
    k, nc = prob.k, prob.n_classes
    order = sorted(range(prob.n_groups),
                   key=lambda p: (-prob.group_sizes[p],
                                  -max(prob.group_counts[p]), p))
    g_counts = [prob.group_counts[p] for p in order]
    g_sizes = [prob.group_sizes[p] for p in order]
    g = prob.n_groups
    # Suffix sums of remaining totals at each depth.
    suffix_counts = [[0] * nc for _ in range(g + 1)]
    suffix_sizes = [0] * (g + 1)
    for i in range(g - 1, -1, -1):
        if i % 1024 == 0 and time.monotonic() > deadline:
            raise _BudgetExhausted(0)
        suffix_sizes[i] = suffix_sizes[i + 1] + g_sizes[i]
        for ci in range(nc):
            suffix_counts[i][ci] = suffix_counts[i + 1][ci] + g_counts[i][ci]

    counts = [[0] * nc for _ in range(k)]
    sizes = [0] * k
    chosen = [-1] * g
    nodes = [0]

    def deficits_ok(depth: int) -> bool:
        # Aggregate deficit must be coverable by remaining samples, and
        # by the capped contribution of remaining groups (a group goes
        # to one fold, so it can reduce the total deficit for a class
        # by at most the largest single-fold deficit, and by at most
        # its own count). Remaining samples must also fit in the
        # aggregate remaining capacity.
        for ci in range(nc):
            if time.monotonic() > deadline:
                raise _BudgetExhausted(nodes[0])
            deficit = 0
            max_deficit = 0
            capacity = 0
            for f in range(k):
                d = prob.lo[ci] - counts[f][ci]
                if d > 0:
                    deficit += d
                    if d > max_deficit:
                        max_deficit = d
                capacity += prob.hi[ci] - counts[f][ci]
            remaining = suffix_counts[depth][ci]
            if deficit > remaining or remaining > capacity:
                return False
            if deficit > 0:
                cover = 0
                for i in range(depth, g):
                    c = g_counts[i][ci]
                    cover += c if c < max_deficit else max_deficit
                    if cover >= deficit:
                        break
                if cover < deficit:
                    return False
        deficit = 0
        max_deficit = 0
        capacity = 0
        for f in range(k):
            d = prob.lo_size - sizes[f]
            if d > 0:
                deficit += d
                if d > max_deficit:
                    max_deficit = d
            capacity += prob.hi_size - sizes[f]
        remaining = suffix_sizes[depth]
        if deficit > remaining or remaining > capacity:
            return False
        if deficit > 0:
            cover = 0
            for i in range(depth, g):
                s = g_sizes[i]
                cover += s if s < max_deficit else max_deficit
                if cover >= deficit:
                    break
            if cover < deficit:
                return False
        return True

    # The recursion limit is process-wide, so concurrent exact
    # searches in threads can restore each other's limit. The search
    # itself keeps no shared state, but this guard is not thread-safe;
    # run exact search in one thread or one process per search.
    _old_recursion_limit = sys.getrecursionlimit()
    _depth = 0
    _frame = sys._getframe()
    while _frame is not None:
        _depth += 1
        _frame = _frame.f_back
    _needed = _depth + g + 1000
    if _old_recursion_limit < _needed:
        sys.setrecursionlimit(_needed)

    def dfs(depth: int) -> bool:
        if nodes[0] >= node_budget:
            raise _BudgetExhausted(nodes[0])
        nodes[0] += 1
        if time.monotonic() > deadline:
            raise _BudgetExhausted(nodes[0])
        if depth == g:
            try:
                return _penalty(prob, counts, sizes, deadline) == 0
            except _BudgetExhausted:
                raise _BudgetExhausted(nodes[0])
        if not deficits_ok(depth):
            return False
        gc, gs = g_counts[depth], g_sizes[depth]
        seen_states = set()
        # Try folds in order of resulting penalty (find witnesses fast);
        # ordering does not affect completeness.
        candidates = []
        for f in range(k):
            if time.monotonic() > deadline:
                raise _BudgetExhausted(nodes[0])
            if sizes[f] + gs > prob.hi_size:
                continue
            if any(counts[f][ci] + gc[ci] > prob.hi[ci] for ci in range(nc)):
                continue
            state = (sizes[f], tuple(counts[f]))
            if state in seen_states:
                continue
            seen_states.add(state)
            before = _fold_penalty(prob, counts, sizes, f)
            for ci in range(nc):
                counts[f][ci] += gc[ci]
            sizes[f] += gs
            candidates.append(
                (_fold_penalty(prob, counts, sizes, f) - before, f))
            for ci in range(nc):
                counts[f][ci] -= gc[ci]
            sizes[f] -= gs
        candidates.sort()
        for _, f in candidates:
            for ci in range(nc):
                counts[f][ci] += gc[ci]
            sizes[f] += gs
            chosen[depth] = f
            if dfs(depth + 1):
                return True
            for ci in range(nc):
                counts[f][ci] -= gc[ci]
            sizes[f] -= gs
            chosen[depth] = -1
        return False

    try:
        found = dfs(0)
    finally:
        if sys.getrecursionlimit() != _old_recursion_limit:
            sys.setrecursionlimit(_old_recursion_limit)
    if not found:
        return None, nodes[0]
    group_fold = [-1] * g
    for depth, pos in enumerate(order):
        group_fold[pos] = chosen[depth]
    return group_fold, nodes[0]


# --------------------------------------------------------------------------
# Public entry points
# --------------------------------------------------------------------------

def _make_certificate(prob: _Problem, verdict, group_fold, reasons,
                      method, nodes) -> Certificate:
    if verdict is Verdict.FEASIBLE:
        assignment = tuple(group_fold[prob.sample_group_pos[i]]
                           for i in range(prob.n))
        # Defense in depth: never issue FEASIBLE on an unverified witness.
        violations = verify_assignment(
            prob.y, prob.groups, assignment, prob.k, prob.req)
        if violations:
            raise RuntimeError(
                "internal error: witness failed verification: "
                + "; ".join(v.message for v in violations))
        return Certificate(
            verdict=verdict, n_splits=prob.k, classes=prob.classes,
            assignment=assignment,
            group_assignment={prob.group_ids[p]: group_fold[p]
                              for p in range(prob.n_groups)},
            fold_counts=prob.fold_counts_for(group_fold),
            reasons=tuple(reasons), method=method, search_nodes=nodes,
            fingerprint=prob.fingerprint(),
            group_ids=tuple(prob.group_ids))
    return Certificate(
        verdict=verdict, n_splits=prob.k, classes=prob.classes,
        assignment=None, group_assignment=None, fold_counts=(),
        reasons=tuple(reasons), method=method, search_nodes=nodes,
        fingerprint=prob.fingerprint(),
        group_ids=tuple(prob.group_ids))


def _check_time_budget(time_budget):
    """Validate and canonicalize a time budget in seconds."""
    if _as_int(time_budget) is not None:
        time_budget = _as_int(time_budget)
    elif isinstance(time_budget, numbers.Real) and not isinstance(
            time_budget, bool):
        if time_budget < 0:
            raise ValueError(
                "time_budget must be a finite number of seconds "
                f"between 0 and {10**18}, got a negative value")
        try:
            time_budget = float(time_budget)
        except OverflowError:
            raise ValueError(
                "time_budget must be a finite number of seconds "
                f"between 0 and {10**18}, got a value too large "
                "to represent")
    if isinstance(time_budget, bool) or not isinstance(
            time_budget, (int, float)) or (
            isinstance(time_budget, (int, float)) and time_budget > 10**18) or (
            isinstance(time_budget, float)
            and not math.isfinite(time_budget)) or time_budget < 0:
        raise ValueError(
            "time_budget must be a finite int or float (real number) "
            f"between 0 and 10**18, got {time_budget!r}")
    return time_budget


def certify(y, groups=None, n_splits=5, requirements=None, *,
            node_budget=200_000, time_budget=30.0,
            heuristic_restarts=25, seed=0) -> Certificate:
    """Certify whether a group-respecting split can meet the requirements.

    Order of attack: necessary conditions (linear-time infeasibility
    proofs), a constructive binary-presence fast path, a heuristic
    witness search (can only prove feasibility),
    then exact backtracking with sound pruning (proves either way, or
    exhausts ``node_budget`` / ``time_budget`` and returns UNKNOWN).
    Exact search is skipped, returning UNKNOWN, when there are more
    than 2000 groups and the heuristic found no witness.
    """
    req = requirements if requirements is not None else Requirements()
    node_budget = _check_int("node_budget", node_budget)
    heuristic_restarts = _check_int("heuristic_restarts", heuristic_restarts)
    seed = _check_int("seed", seed)
    time_budget = _check_time_budget(time_budget)
    prob = _Problem(y, groups, n_splits, req)
    deadline = time.monotonic() + time_budget

    violations = _necessary_condition_violations(prob)
    if violations:
        return _make_certificate(prob, Verdict.INFEASIBLE, None, violations,
                                 "necessary_condition", 0)

    witness = _binary_presence_witness(prob)
    if witness is not None:
        return _make_certificate(
            prob, Verdict.FEASIBLE, witness,
            [Reason("binary_presence_construction",
                    "binary presence requirements: at least k groups "
                    "bear each class, which is also sufficient by "
                    "explicit construction; witness re-verified")],
            "constructive", 0)

    witness = _heuristic_witness(prob, heuristic_restarts, seed, deadline)
    if witness is not None:
        return _make_certificate(
            prob, Verdict.FEASIBLE, witness,
            [Reason("witness_found",
                    "heuristic search found an assignment meeting every "
                    "bound; it was re-verified by a separate recount")],
            "heuristic", 0)

    if prob.n_groups > 2000:
        return _make_certificate(
            prob, Verdict.UNKNOWN, None,
            [Reason("exact_search_skipped_large_instance",
                    f"{prob.n_groups} groups exceeds the exact-search "
                    f"limit of 2000 and the heuristic found no witness; "
                    f"feasibility is undecided, not disproved",
                    {"n_groups": prob.n_groups})],
            "budget", 0)

    try:
        witness, nodes = _exact_search(prob, node_budget, deadline)
    except _BudgetExhausted as exhausted:
        return _make_certificate(
            prob, Verdict.UNKNOWN, None,
            [Reason("search_budget_exhausted",
                    f"exact search exceeded its budget (node budget "
                    f"{node_budget}, time budget {time_budget}s) without "
                    f"a witness or an exhaustion proof; feasibility is "
                    f"undecided, not disproved",
                    {"node_budget": node_budget,
                     "time_budget": time_budget,
                     "search_nodes": exhausted.nodes})],
            "budget", exhausted.nodes)
    if witness is not None:
        return _make_certificate(
            prob, Verdict.FEASIBLE, witness,
            [Reason("witness_found",
                    "exact search found an assignment meeting every "
                    "bound; it was re-verified by a separate recount",
                    {"search_nodes": nodes})],
            "exact_search", nodes)
    return _make_certificate(
        prob, Verdict.INFEASIBLE, None,
        [Reason("exact_search_exhausted",
                f"exact search explored {nodes} nodes and exhausted "
                f"the assignment space of {prob.n_groups} groups to "
                f"{prob.k} folds under sound pruning and fold "
                f"symmetry; no assignment meets the bounds. This "
                f"certificate is reproducible by rerunning certify "
                f"on the same input with sufficient node and time "
                f"budgets "
                f"(see fingerprint); it is "
                f"not a short proof",
                {"search_nodes": nodes, "n_groups": prob.n_groups,
                 "k": prob.k, "node_budget": node_budget,
                 "time_budget": time_budget})],
        "exact_search", nodes)


def diagnose_split(y, groups, assignment, n_splits=None, requirements=None,
                   *, node_budget=200_000, time_budget=30.0,
                   heuristic_restarts=25, seed=0) -> Diagnosis:
    """Diagnose a supplied split: VALID, REPAIRABLE, IMPOSSIBLE, UNDECIDED.

    This is the repairable-vs-impossible distinction: a split can fail
    because the splitter chose badly (REPAIRABLE, with a witness split
    that works) or because no split could ever work (IMPOSSIBLE, with
    the proof). UNDECIDED means the certificate search ran out of
    budget; it is not a soft form of impossible.

    Pass n_splits explicitly whenever the design has trailing empty
    folds. When n_splits is omitted it is inferred from the highest
    fold index used in the assignment, so a 3-fold split whose last
    fold is empty is read as a 2-fold split and can be reported
    VALID against the wrong design.
    """
    # Validate search options even when the split is valid, so a
    # caller bug is not hidden until a split fails.
    _check_int("node_budget", node_budget)
    _check_int("heuristic_restarts", heuristic_restarts)
    seed = _check_int("seed", seed)
    time_budget = _check_time_budget(time_budget)
    req = requirements if requirements is not None else Requirements()
    y = _validate_labels(y, "y")
    groups = (_validate_labels(groups, "groups")
              if groups is not None else None)
    assignment = _validate_assignment(assignment)
    if n_splits is None:
        ints = [fi for fi in (_as_int(f) for f in assignment)
                if fi is not None]
        if not ints:
            raise ValueError(
                "cannot infer n_splits: assignment contains no integer "
                "fold indices; pass n_splits explicitly")
        n_splits = max(2, max(ints) + 1)
    if len(assignment) != len(y):
        raise ValueError(
            f"assignment has length {len(assignment)}, expected {len(y)}")
    bad = [f for f in assignment if _as_int(f) is None]
    if bad:
        raise ValueError(
            "assignment fold indices must be integers; "
            f"got {len(bad)} non-integer value(s), first five: "
            f"{bad[:5]!r}")
    assignment = [_as_int(f) for f in assignment]
    violations = verify_assignment(y, groups, assignment, n_splits, req)
    if not violations:
        # The supplied split is itself the witness; do not let a search
        # budget turn a proven-valid split into an undecided one.
        prob = _Problem(y, groups, n_splits, req)
        group_fold = [0] * prob.n_groups
        for i, f in enumerate(assignment):
            group_fold[prob.sample_group_pos[i]] = f
        cert = _make_certificate(
            prob, Verdict.FEASIBLE, group_fold,
            [Reason("supplied_split_valid",
                    "the supplied split meets every bound and keeps "
                    "every group in one fold")],
            "supplied_split", 0)
        return Diagnosis(status="VALID", violations=(), certificate=cert)
    cert = certify(y, groups, n_splits, req, node_budget=node_budget,
                   time_budget=time_budget,
                   heuristic_restarts=heuristic_restarts, seed=seed)
    if cert.verdict is Verdict.FEASIBLE:
        status = "REPAIRABLE"
    elif cert.verdict is Verdict.INFEASIBLE:
        status = "IMPOSSIBLE"
    else:
        status = "UNDECIDED"
    return Diagnosis(status=status, violations=tuple(violations),
                     certificate=cert)
