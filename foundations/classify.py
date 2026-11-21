"""Classify THINGS concepts from one participant's training EEG.

    python -m foundations.classify --subject 1

Only the training partition is read. Concepts and images are chosen by hash
(`eegdec.data.splits`): per concept, some images fit the models and the rest
validate them. Every setting (kNN's k, the L2 strength, the hidden-layer
width, the number of PCA components) is chosen by cross-validation over the
fitting images, with all examples of one image in the same fold. The chosen
setting is then refitted on all fitting images and scored once on the
validation images, so the validation images never influence a choice.
"""

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import numpy.typing as npt
from pydantic import Field

from eegdec.config import (
    ConfigError,
    FrozenConfig,
    PathsConfig,
    ThingsEEG2Config,
    load_config,
)
from eegdec.data.manifest import Manifest
from eegdec.data.splits import concept_folds, concept_split
from eegdec.data.things_eeg2 import EEGSplit, load_things_eeg2
from foundations.features import FeatureKind, FeaturePipeline, pseudo_trials
from foundations.knn import KNearestNeighbors
from foundations.mlp import TwoLayerNetwork
from foundations.softmax import SGD, SoftmaxClassifier

Classifier = Literal["knn-l2", "knn-correlation", "softmax", "mlp"]
CLASSIFIERS: tuple[Classifier, ...] = ("knn-l2", "knn-correlation", "softmax", "mlp")
FEATURES: tuple[FeatureKind, ...] = ("raw", "windows", "pca")

DEFAULT_CONFIG = Path("configs/foundations/classify50.yaml")
DEFAULT_DATA_CONFIG = Path("configs/data/things_eeg2.yaml")
DEFAULT_MANIFEST = Path("datasets.lock.yaml")

FloatArray = npt.NDArray[np.float64]
IndexArray = npt.NDArray[np.intp]
Setting = dict[str, float]
Positive = Annotated[int, Field(ge=1)]
NonNegative = Annotated[float, Field(ge=0)]
Model = KNearestNeighbors | SoftmaxClassifier | TwoLayerNetwork


class SGDConfig(FrozenConfig):
    """Minibatch SGD settings, shared by the softmax classifier and the network."""

    learning_rate: float = Field(gt=0)
    momentum: float = Field(ge=0, lt=1)
    batch_size: int = Field(ge=1)
    epochs: int = Field(ge=1)


class ClassifyConfig(FrozenConfig):
    """The concept split, the cross-validation and the grids it searches."""

    seed: int
    n_concepts: int = Field(ge=2)
    n_validation: int = Field(ge=1)
    n_folds: int = Field(ge=2)
    repetitions_averaged: tuple[Positive, ...] = Field(min_length=1)
    window_ms: int = Field(gt=0)
    pca_components: tuple[Positive, ...] = Field(min_length=1)
    knn_k: tuple[Positive, ...] = Field(min_length=1)
    softmax_reg: tuple[NonNegative, ...] = Field(min_length=1)
    mlp_hidden: tuple[Positive, ...] = Field(min_length=1)
    mlp_reg: tuple[NonNegative, ...] = Field(min_length=1)
    sgd: SGDConfig


@dataclass(frozen=True)
class Result:
    """One cell of the comparison: averaging, features and classifier."""

    repetitions_averaged: int
    features: str
    classifier: str
    setting: Setting  # chosen by cross-validation
    n_fitting_examples: int
    n_validation_examples: int
    cv_accuracy: float  # mean over folds of the fitting images
    validation_accuracy: float


@dataclass(frozen=True)
class Report:
    """Everything the run produced, in JSON-ready types."""

    subject: int
    seed: int
    concepts: list[str]
    n_fitting_images: int
    n_validation_images: int
    chance: float
    results: list[Result]


def run(
    split: EEGSplit, config: ClassifyConfig, *, sfreq_hz: int, subject: int
) -> Report:
    """Run the full comparison on one participant's training partition."""
    samples_per_window = _samples_per_window(
        config.window_ms, sfreq_hz, split.eeg.shape[-1]
    )
    chosen = concept_split(
        split.image_ids,
        split.concepts,
        n_concepts=config.n_concepts,
        n_validation=config.n_validation,
        seed=config.seed,
    )
    image_folds = concept_folds(
        [split.image_ids[r] for r in chosen.fit_rows],
        [split.concepts[r] for r in chosen.fit_rows],
        n_folds=config.n_folds,
        seed=config.seed,
    )
    fit_eeg = split.eeg[chosen.fit_rows]
    validation_eeg = split.eeg[chosen.validation_rows]

    results = []
    for k in config.repetitions_averaged:
        fit_signals, fit_images = pseudo_trials(fit_eeg, k)
        fit_labels = chosen.fit_labels[fit_images]
        # Every example of an image inherits that image's fold.
        folds = image_folds[fit_images]
        validation_signals, validation_images = pseudo_trials(validation_eeg, k)
        validation_labels = chosen.validation_labels[validation_images]
        for kind in FEATURES:
            fold_features = [
                _features(
                    fit_signals[folds != fold],
                    fit_signals[folds == fold],
                    kind,
                    samples_per_window,
                    config,
                )
                for fold in range(config.n_folds)
            ]
            final_features = _features(
                fit_signals, validation_signals, kind, samples_per_window, config
            )
            for classifier in CLASSIFIERS:
                best_setting: Setting = {}
                best_score = -1.0
                for setting in candidate_settings(classifier, kind, config):
                    score = float(
                        np.mean(
                            [
                                _accuracy(
                                    classifier,
                                    setting,
                                    *leading_columns(fold_features[fold], setting),
                                    fit_labels[folds != fold],
                                    fit_labels[folds == fold],
                                    config,
                                )
                                for fold in range(config.n_folds)
                            ]
                        )
                    )
                    # Strictly better only: ties keep the earlier, simpler setting.
                    if score > best_score:
                        best_setting, best_score = setting, score
                validation = _accuracy(
                    classifier,
                    best_setting,
                    *leading_columns(final_features, best_setting),
                    fit_labels,
                    validation_labels,
                    config,
                )
                results.append(
                    Result(
                        repetitions_averaged=k,
                        features=kind,
                        classifier=classifier,
                        setting=best_setting,
                        n_fitting_examples=int(fit_labels.size),
                        n_validation_examples=int(validation_labels.size),
                        cv_accuracy=best_score,
                        validation_accuracy=validation,
                    )
                )
    return Report(
        subject=subject,
        seed=config.seed,
        concepts=list(chosen.concepts),
        n_fitting_images=int(chosen.fit_rows.size),
        n_validation_images=int(chosen.validation_rows.size),
        chance=1.0 / config.n_concepts,
        results=results,
    )


def candidate_settings(
    classifier: Classifier, kind: FeatureKind, config: ClassifyConfig
) -> list[Setting]:
    """Every setting cross-validation compares for one classifier and feature set."""
    shared: list[Setting] = (
        [{"n_components": float(n)} for n in config.pca_components]
        if kind == "pca"
        else [{}]
    )
    own: list[Setting]
    if classifier == "softmax":
        own = [{"reg": reg} for reg in config.softmax_reg]
    elif classifier == "mlp":
        own = [
            {"hidden": float(hidden), "reg": reg}
            for hidden in config.mlp_hidden
            for reg in config.mlp_reg
        ]
    else:
        own = [{"k": float(k)} for k in config.knn_k]
    return [a | b for a in shared for b in own]


def format_table(report: Report) -> str:
    """Validation accuracy in percent, one row per feature set and classifier."""
    ks = sorted({r.repetitions_averaged for r in report.results})
    lines = [
        f"sub-{report.subject:02d}: {len(report.concepts)} concepts, "
        f"{report.n_fitting_images} fitting and {report.n_validation_images} "
        f"validation images; chance {100 * report.chance:.1f}%",
        "validation accuracy (%) by repetitions averaged per example",
        f"{'features':<10}{'classifier':<17}" + "".join(f"{f'k={k}':>7}" for k in ks),
    ]
    for kind in FEATURES:
        for classifier in CLASSIFIERS:
            cells = {
                r.repetitions_averaged: r.validation_accuracy
                for r in report.results
                if r.features == kind and r.classifier == classifier
            }
            values = "".join(f"{100 * cells[k]:>7.1f}" for k in ks)
            lines.append(f"{kind:<10}{classifier:<17}{values}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the comparison for one participant and save the report."""
    parser = argparse.ArgumentParser(prog="python -m foundations.classify")
    parser.add_argument("--subject", type=int, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-config", type=Path, default=DEFAULT_DATA_CONFIG)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args(argv)
    try:
        paths = PathsConfig.from_env()
        config = load_config(args.config, ClassifyConfig)
        data_config = load_config(args.data_config, ThingsEEG2Config)
        manifest = load_config(args.manifest, Manifest)
        if not paths.data_root.is_dir():
            raise ConfigError(
                [
                    f"error: data root {paths.data_root} does not exist; "
                    "download the data or set EEGDEC_DATA_ROOT"
                ]
            )
        split = load_things_eeg2(
            subject=args.subject,
            partition="training",
            config=data_config,
            data_root=paths.data_root,
            manifest=manifest,
        )
        report = run(split, config, sfreq_hz=data_config.sfreq_hz, subject=args.subject)
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 1
    out_dir = paths.runs_root / args.config.stem / f"sub-{args.subject:02d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    table = format_table(report)
    (out_dir / "results.json").write_text(
        json.dumps(asdict(report), indent=2), encoding="utf-8"
    )
    (out_dir / "results.txt").write_text(table + "\n", encoding="utf-8")
    print(table)
    print(f"wrote 2 files to {out_dir}")
    return 0


def _samples_per_window(window_ms: int, sfreq_hz: int, n_times: int) -> int:
    samples, remainder = divmod(window_ms * sfreq_hz, 1000)
    if remainder or samples < 1 or n_times % samples:
        raise ConfigError(
            [
                f"error: window_ms: {window_ms} ms must be a whole number of samples "
                f"at {sfreq_hz} Hz that divides the {n_times} time points"
            ]
        )
    return samples


def _features(
    fit_signals: FloatArray,
    eval_signals: FloatArray,
    kind: FeatureKind,
    samples_per_window: int,
    config: ClassifyConfig,
) -> tuple[FloatArray, FloatArray]:
    """Fitting and evaluation features, with statistics from the fitting side.

    For PCA the largest component count is fitted once: components come in
    order of variance, so smaller counts are the leading columns.
    """
    pipeline = FeaturePipeline.fit(
        fit_signals,
        kind=kind,
        samples_per_window=samples_per_window,
        n_components=max(config.pca_components) if kind == "pca" else None,
    )
    return pipeline.transform(fit_signals), pipeline.transform(eval_signals)


def leading_columns(
    features: tuple[FloatArray, FloatArray], setting: Setting
) -> tuple[FloatArray, FloatArray]:
    """The first `n_components` columns when the setting names a count.

    PCA features are ordered by variance, so these are the strongest components.
    """
    if "n_components" not in setting:
        return features
    n = int(setting["n_components"])
    return features[0][:, :n], features[1][:, :n]


def _accuracy(
    classifier: Classifier,
    setting: Setting,
    fit_features: FloatArray,
    eval_features: FloatArray,
    fit_labels: IndexArray,
    eval_labels: IndexArray,
    config: ClassifyConfig,
) -> float:
    model: Model
    # Both trained models use the same optimizer settings and seed, so the
    # comparison changes the model, not the training.
    sgd = SGD(**config.sgd.model_dump())
    if classifier == "softmax":
        model = SoftmaxClassifier.fit(
            fit_features,
            fit_labels,
            reg=setting["reg"],
            sgd=sgd,
            seed=config.seed,
            n_classes=config.n_concepts,
        )
    elif classifier == "mlp":
        model = TwoLayerNetwork.fit(
            fit_features,
            fit_labels,
            hidden=int(setting["hidden"]),
            reg=setting["reg"],
            sgd=sgd,
            seed=config.seed,
            n_classes=config.n_concepts,
        )
    else:
        model = KNearestNeighbors.fit(
            fit_features,
            fit_labels,
            k=int(setting["k"]),
            distance="l2" if classifier == "knn-l2" else "correlation",
        )
    return float(np.mean(model.predict(eval_features) == eval_labels))


if __name__ == "__main__":
    raise SystemExit(main())
