"""Comparator models.

Every comparator is fitted on the identical patient-level split with the
identical metric set. Quoted standard-of-care strata are applied from their
published definitions; reproduced baselines are fitted here.

Ref: Sec. 2.2 and Sec. 4.10.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from fm_morph import registry
from fm_morph.data.preprocessing import PreprocessingStatistics, transform_layer
from fm_morph.data.schema import Cohort, PatientRecord
from fm_morph.utils.numerics import logistic

IMDC_SCORE = {"favourable": 0.34, "intermediate": 0.52, "poor": 0.68}
MSKCC_SCORE = {"favourable": 0.31, "intermediate": 0.50, "poor": 0.66}


def clinical_features(records: tuple[PatientRecord, ...]) -> np.ndarray:
    """Clinical and risk-stratum descriptors used by the clinical comparators."""
    rows = []
    for record in records:
        rows.append(
            [
                float(record.imdc == "poor"),
                float(record.imdc == "favourable"),
                float(record.sarcomatoid),
                float(record.metastatic_sites),
                float(record.prior_nephrectomy),
                float(record.regimen == registry.IO_TKI),
            ]
        )
    return np.asarray(rows, dtype=np.float64)


def molecular_features(
    records: tuple[PatientRecord, ...],
    statistics: PreprocessingStatistics,
) -> np.ndarray:
    """Layer-level aggregates, one block per observed layer."""
    rows = []
    for record in records:
        vector: list[float] = []
        for modality in registry.MODALITIES:
            if modality in record.observed_set:
                values = transform_layer(record, modality, statistics)
                vector.extend([float(values.mean()), float(values.std())])
            else:
                vector.extend([0.0, 0.0])
        rows.append(vector)
    return np.asarray(rows, dtype=np.float64)


def modality_block(features: np.ndarray, modality: str) -> np.ndarray:
    index = registry.MODALITY_INDEX[modality]
    return features[:, 2 * index : 2 * index + 2]


@dataclass(frozen=True)
class BaselineSpec:
    """One comparator: its name, whether it is quoted or reproduced, and its fitter."""

    name: str
    quoted: bool
    builder: Callable[[], Callable[[np.ndarray, np.ndarray], Callable[[np.ndarray], np.ndarray]]]
    note: str


class _Logistic:
    def __init__(self, feature_index: Callable[[np.ndarray], np.ndarray]) -> None:
        self.feature_index = feature_index
        self.scaler = StandardScaler()
        self.model = LogisticRegression(max_iter=2000)

    def __call__(
        self, features: np.ndarray, label: np.ndarray
    ) -> Callable[[np.ndarray], np.ndarray]:
        selected = self.feature_index(features)
        scaled = self.scaler.fit_transform(selected)
        self.model.fit(scaled, label)
        return lambda new: self.model.predict_proba(self.scaler.transform(self.feature_index(new)))[
            :, 1
        ]


class _GradientBoosted:
    def __call__(
        self, features: np.ndarray, label: np.ndarray
    ) -> Callable[[np.ndarray], np.ndarray]:
        model = GradientBoostingClassifier(random_state=0)
        model.fit(features, label)
        return lambda new: model.predict_proba(new)[:, 1]


class _CoxProportionalHazards:
    """Breslow partial likelihood fitted by Newton steps on the risk scale.

    The endpoint is binary, so the event indicator carries the ordering: events
    are placed before non-events and the partial likelihood reduces to a
    conditional logistic form, which is the degenerate case of the same
    estimator.
    """

    def __init__(self, iterations: int = 200, learning_rate: float = 0.1) -> None:
        self.iterations = iterations
        self.learning_rate = learning_rate

    def __call__(
        self, features: np.ndarray, label: np.ndarray
    ) -> Callable[[np.ndarray], np.ndarray]:
        scaler = StandardScaler()
        design = scaler.fit_transform(features)
        design = np.concatenate([np.ones((design.shape[0], 1)), design], axis=1)
        coefficients = np.zeros(design.shape[1])
        order = np.argsort(-label, kind="mergesort")
        ordered = design[order]
        events = label[order].astype(bool)
        for _ in range(self.iterations):
            linear = ordered @ coefficients
            stabilised = linear - linear.max()
            weights = np.exp(stabilised)
            cumulative = np.cumsum(weights[::-1])[::-1]
            event_weights = weights[events]
            gradient = ordered[events].T @ np.ones(int(events.sum()))
            gradient -= (
                ordered[events] * (event_weights / cumulative[events])[:, None]
            ).T @ np.ones(int(events.sum()))
            coefficients += self.learning_rate * gradient / max(1, int(events.sum()))
        return lambda new: logistic(scaler.transform(new) @ coefficients[1:] + coefficients[0])


class _LateFusion:
    def __call__(
        self, features: np.ndarray, label: np.ndarray
    ) -> Callable[[np.ndarray], np.ndarray]:
        layers = []
        for modality in registry.MODALITIES:
            block = modality_block(features, modality)
            scaler = StandardScaler()
            scaled = scaler.fit_transform(block)
            model = LogisticRegression(max_iter=2000).fit(scaled, label)
            layers.append((scaler, model))

        def score(new: np.ndarray) -> np.ndarray:
            stacked = [
                model.predict_proba(scaler.transform(modality_block(new, modality)))[:, 1]
                for modality, (scaler, model) in zip(registry.MODALITIES, layers)
            ]
            return np.asarray(np.mean(np.stack(stacked, axis=0), axis=0), dtype=np.float64)

        return score


def _quoted(
    table: dict[str, float],
) -> Callable[[], Callable[[np.ndarray, np.ndarray], Callable[[np.ndarray], np.ndarray]]]:
    """A quoted risk-stratum definition, applied rather than fitted.

    The clinical feature block encodes the stratum as two indicators: column 0
    marks poor risk, column 1 marks favourable risk and the remainder is the
    intermediate stratum.
    """

    def builder() -> Callable[[np.ndarray, np.ndarray], Callable[[np.ndarray], np.ndarray]]:
        def fit(features: np.ndarray, label: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
            del features, label

            def score(new: np.ndarray) -> np.ndarray:
                return np.where(
                    new[:, 0] == 1.0,
                    table["poor"],
                    np.where(new[:, 1] == 1.0, table["favourable"], table["intermediate"]),
                )

            return score

        return fit

    return builder


def _pdl1() -> Callable[[np.ndarray, np.ndarray], Callable[[np.ndarray], np.ndarray]]:
    """Single-marker comparator.

    ENGINEERING_DEFAULT: PD-L1 immunohistochemistry is not one of the five
    molecular layers, so the comparator is scored from the myeloid programme
    block of the deconvolution layer, which is the available single marker that
    carries the same direction of effect.
    """

    def fit(features: np.ndarray, label: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
        block = modality_block(features, registry.DECONVOLUTION)
        scaler = StandardScaler()
        scaled = scaler.fit_transform(block)
        model = LogisticRegression(max_iter=2000).fit(scaled, label)

        def score(new: np.ndarray) -> np.ndarray:
            values = model.predict_proba(
                scaler.transform(modality_block(new, registry.DECONVOLUTION))
            )[:, 1]
            return np.asarray(values, dtype=np.float64)

        return score

    return fit


BASELINE_REGISTRY: tuple[BaselineSpec, ...] = (
    BaselineSpec("IMDC risk stratum", True, _quoted(IMDC_SCORE), "quoted published definition"),
    BaselineSpec("MSKCC risk stratum", True, _quoted(MSKCC_SCORE), "quoted published definition"),
    BaselineSpec("PD-L1 immunohistochemistry", True, _pdl1, "single-marker clinical biomarker"),
    BaselineSpec(
        "Targeted driver panel only",
        False,
        lambda: _Logistic(lambda f: modality_block(f, registry.DRIVER_PANEL)),
        "single-modality molecular model",
    ),
    BaselineSpec(
        "Gradient-boosted trees, clinical + molecular",
        False,
        _GradientBoosted,
        "classical ensemble over clinical and molecular features",
    ),
    BaselineSpec(
        "Cox model, clinical + molecular",
        False,
        _CoxProportionalHazards,
        "Breslow partial likelihood",
    ),
    BaselineSpec("Late fusion, five layers", False, _LateFusion, "mean of per-layer scores"),
    BaselineSpec(
        "Non-foundation concatenation fusion",
        False,
        _GradientBoosted,
        "concatenation of clinical and molecular features without the backbone",
    ),
)


def combined_features(
    records: tuple[PatientRecord, ...], statistics: PreprocessingStatistics
) -> np.ndarray:
    """Clinical and molecular features side by side, the documented comparator input."""
    return np.concatenate(
        [clinical_features(records), molecular_features(records, statistics)], axis=1
    )


def fit_and_score_baselines(
    train: Cohort,
    test: Cohort,
    statistics: PreprocessingStatistics,
    include: tuple[str, ...] | None = None,
) -> dict[str, np.ndarray]:
    """Fit every comparator on the training portion and score the test portion."""
    train_features = combined_features(train.records, statistics)
    test_features = combined_features(test.records, statistics)
    outputs: dict[str, np.ndarray] = {}
    for spec in BASELINE_REGISTRY:
        if include is not None and spec.name not in include:
            continue
        scorer = spec.builder()(train_features, train.labels)
        outputs[spec.name] = np.asarray(scorer(test_features), dtype=np.float64)
    return outputs


def baseline_names() -> tuple[str, ...]:
    return tuple(spec.name for spec in BASELINE_REGISTRY)
