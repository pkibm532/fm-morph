"""Patient and site aware partitioning of the retrospective cohort.

The split is patient-disjoint and stratified by site and outcome so that the
development, internal-validation and retrospective-test portions carry the
declared sizes and near-identical event rates. Fitted preprocessing statistics
and the operating point are held to the portions the manuscript restricts them
to: development for fitting, internal validation for early stopping and the
Youden operating point, and the retrospective test portion for reporting.

Ref: Sec. 4.9 and Note 1, Table 1.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fm_morph import registry
from fm_morph.data.schema import Cohort, PatientRecord

PORTIONS: tuple[str, ...] = ("development", "internal_validation", "retrospective_test")


@dataclass(frozen=True)
class SplitAssignment:
    """Patient identifiers assigned to each portion of the retrospective arm."""

    development: tuple[str, ...]
    internal_validation: tuple[str, ...]
    retrospective_test: tuple[str, ...]

    def as_dict(self) -> dict[str, tuple[str, ...]]:
        return {
            "development": self.development,
            "internal_validation": self.internal_validation,
            "retrospective_test": self.retrospective_test,
        }

    def all_ids(self) -> tuple[str, ...]:
        return self.development + self.internal_validation + self.retrospective_test

    def partition_of(self, patient_id: str) -> str:
        for name, members in self.as_dict().items():
            if patient_id in members:
                return name
        raise KeyError(f"{patient_id} is not assigned to any portion")


def _allocate_portion_counts(size: int, shares: tuple[int, ...]) -> tuple[int, ...]:
    """Split ``size`` items across portions by largest remainder."""
    total = sum(shares)
    raw = np.asarray(shares, dtype=np.float64) / total * size
    integer = np.floor(raw).astype(np.int64)
    deficit = size - int(integer.sum())
    for index in np.argsort(-(raw - integer), kind="mergesort")[:deficit]:
        integer[index] += 1
    return (int(integer[0]), int(integer[1]), int(integer[2]))


DECLARED_PORTION_SIZES: tuple[int, int, int] = (
    registry.DEVELOPMENT_PATIENTS,
    registry.INTERNAL_VALIDATION_PATIENTS,
    registry.RETROSPECTIVE_TEST_PATIENTS,
)


def scaled_portion_sizes(patients: int) -> tuple[int, int, int]:
    """Portion sizes for a cohort of the given size, by largest remainder."""
    raw = np.asarray(DECLARED_PORTION_SIZES, dtype=np.float64)
    raw = raw / raw.sum() * patients
    integer = np.floor(raw).astype(np.int64)
    deficit = patients - int(integer.sum())
    for index in np.argsort(-(raw - integer), kind="mergesort")[:deficit]:
        integer[index] += 1
    return (int(integer[0]), int(integer[1]), int(integer[2]))


def stratified_patient_split(
    cohort: Cohort,
    sizes: tuple[int, int, int] | None = None,
    seed: int = 20260101,
) -> SplitAssignment:
    """Patient-disjoint, site- and outcome-stratified partition with exact sizes."""
    resolved = sizes if sizes is not None else scaled_portion_sizes(len(cohort.records))
    if sum(resolved) != len(cohort.records):
        raise ValueError(
            f"portion sizes sum to {sum(resolved)} but the cohort holds {len(cohort.records)} records"
        )
    sizes = resolved
    rng = np.random.default_rng(seed)
    buckets: dict[tuple[str, int], list[PatientRecord]] = {}
    for record in cohort.records:
        buckets.setdefault((record.site, record.label), []).append(record)

    assignment: dict[str, list[str]] = {name: [] for name in PORTIONS}
    for key in sorted(buckets):
        members = buckets[key]
        order = rng.permutation(len(members))
        shuffled = [members[int(position)] for position in order]
        counts = _allocate_portion_counts(len(shuffled), sizes)
        offset = 0
        for name, count in zip(PORTIONS, counts):
            assignment[name].extend(
                record.patient_id for record in shuffled[offset : offset + count]
            )
            offset += count

    assignment = _rebalance(assignment, sizes)
    for name in PORTIONS:
        rng.shuffle(assignment[name])
    return SplitAssignment(
        development=tuple(assignment["development"]),
        internal_validation=tuple(assignment["internal_validation"]),
        retrospective_test=tuple(assignment["retrospective_test"]),
    )


def _rebalance(
    assignment: dict[str, list[str]], sizes: tuple[int, int, int]
) -> dict[str, list[str]]:
    """Move single patients between portions until each carries its exact size."""
    for _ in range(10_000):
        over = []
        under = []
        for name, target in zip(PORTIONS, sizes):
            gap = len(assignment[name]) - target
            if gap > 0:
                over.append((name, gap))
            elif gap < 0:
                under.append((name, -gap))
        if not over and not under:
            return assignment
        if not over or not under:
            raise RuntimeError("portion sizes are not reachable from the stratified allocation")
        donor, available = over[0]
        receiver, needed = under[0]
        moved = min(available, needed)
        chunk = assignment[donor][-moved:]
        del assignment[donor][-moved:]
        assignment[receiver].extend(chunk)
    raise RuntimeError("rebalancing did not converge")


def split_cohort(cohort: Cohort, assignment: SplitAssignment) -> dict[str, Cohort]:
    """Materialise each portion as its own cohort."""
    mapping = {record.patient_id: record for record in cohort.records}
    result: dict[str, Cohort] = {}
    for name, members in assignment.as_dict().items():
        result[name] = Cohort(name, tuple(mapping[patient_id] for patient_id in members))
    return result


def leakage_report(cohort: Cohort, assignment: SplitAssignment) -> dict[str, float]:
    """Assertions that would fail if a patient were shared between portions."""
    portions = assignment.as_dict()
    counted: dict[str, int] = {}
    for members in portions.values():
        for patient_id in members:
            counted[patient_id] = counted.get(patient_id, 0) + 1
    duplicates = sum(1 for value in counted.values() if value > 1)
    covered = len(counted)
    return {
        "patients": float(len(cohort.records)),
        "assigned": float(covered),
        "duplicated": float(duplicates),
        "unassigned": float(len(cohort.records) - covered),
        "prevalence_deviation": float(
            max(
                abs(portion.prevalence - cohort.prevalence)
                for portion in split_cohort(cohort, assignment).values()
            )
        ),
    }
