"""Tests for the cross-validated baseline experiment."""

from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from eegdec.config import ConfigError
from eegdec.data.splits import concept_split
from eegdec.data.things_eeg2 import EEGSplit
from foundations import classify
from foundations.classify import (
    ClassifyConfig,
    SGDConfig,
    candidate_settings,
    leading_columns,
    run,
)
from foundations.mlp import TwoLayerNetwork

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG = ClassifyConfig(
    seed=0,
    n_concepts=6,
    n_validation=2,
    n_folds=4,
    repetitions_averaged=(1, 4),
    window_ms=50,
    pca_components=(2, 8),
    knn_k=(1, 3),
    softmax_reg=(0.01, 1.0),
    mlp_hidden=(4, 16),
    mlp_reg=(0.01, 1.0),
    sgd=SGDConfig(learning_rate=0.05, momentum=0.9, batch_size=16, epochs=10),
)
CONFIG_YAML = """\
seed: 0
n_concepts: 6
n_validation: 2
n_folds: 4
repetitions_averaged: [1, 4]
window_ms: 50
pca_components: [2, 8]
knn_k: [1, 3]
softmax_reg: [0.01, 1.0]
mlp_hidden: [4, 16]
mlp_reg: [0.01, 1.0]
sgd: {learning_rate: 0.05, momentum: 0.9, batch_size: 16, epochs: 10}
"""


def synthetic(
    concept_size: float, image_size: float, seed: int = 0, *, flipped: bool = False
) -> EEGSplit:
    """8 concepts x 10 images x 4 repetitions x 3 channels x 20 time points.

    Each concept and each image adds its own fixed pattern, scaled by
    `concept_size` and `image_size`, to unit noise in every repetition. With
    `flipped`, each image shows its concept's pattern with a random sign, so a
    concept's examples average to zero and no linear score can pick it out.
    """
    rng = np.random.default_rng(seed)
    concepts = [f"{c:05d}_concept{c}" for c in range(1, 9) for _ in range(10)]
    ids = [f"{c}/image_{i % 10:02d}.jpg" for i, c in enumerate(concepts)]
    labels = np.repeat(np.arange(8), 10)
    concept_patterns = concept_size * rng.standard_normal((8, 1, 3, 20))
    image_patterns = image_size * rng.standard_normal((80, 1, 3, 20))
    noise = rng.standard_normal((80, 4, 3, 20))
    signs = rng.choice([-1.0, 1.0], size=(80, 1, 1, 1)) if flipped else 1.0
    concept_signal = signs * concept_patterns[labels]
    return EEGSplit(
        eeg=(concept_signal + image_patterns + noise).astype(np.float32),
        image_ids=tuple(ids),
        concepts=tuple(concepts),
        channels=("O1", "Oz", "O2"),
        times_s=-0.2 + np.arange(20) / 100,
    )


@pytest.fixture(scope="module")
def report() -> classify.Report:
    return run(synthetic(1.0, 0.0), CONFIG, sfreq_hz=100, subject=1)


@pytest.fixture(scope="module")
def flipped() -> tuple[classify.Report, list[dict[str, float]]]:
    """A run on sign-flipped concepts, and the arguments of every network fit."""
    fits: list[dict[str, float]] = []
    fit = TwoLayerNetwork.fit
    recorded = ("hidden", "reg", "seed", "n_classes")

    def recording_fit(*args: Any, **kwargs: Any) -> TwoLayerNetwork:
        fits.append({name: kwargs[name] for name in recorded})
        return fit(*args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(TwoLayerNetwork, "fit", recording_fit)
        data = synthetic(1.0, 0.0, flipped=True)
        return run(data, CONFIG, sfreq_hz=100, subject=1), fits


def test_every_cell_is_reported(report: classify.Report) -> None:
    assert (report.n_fitting_images, report.n_validation_images) == (48, 12)
    assert report.chance == pytest.approx(1 / 6)
    cells = {(r.repetitions_averaged, r.features, r.classifier) for r in report.results}
    assert len(report.results) == len(cells) == 2 * 3 * 4
    # 48 fitting and 12 validation images, each with 4 repetitions.
    sizes = {
        (r.repetitions_averaged, r.n_fitting_examples, r.n_validation_examples)
        for r in report.results
    }
    assert sizes == {(1, 192, 48), (4, 48, 12)}
    for result in report.results:
        grid = candidate_settings(result.classifier, result.features, CONFIG)  # type: ignore[arg-type]
        assert result.setting in grid


def test_a_clear_concept_signal_is_learned(report: classify.Report) -> None:
    for result in report.results:
        assert result.validation_accuracy > 2 * report.chance
        if result.repetitions_averaged == 4 and result.features != "windows":
            assert result.validation_accuracy >= 0.9


def test_the_table_has_a_row_per_feature_set_and_classifier(
    report: classify.Report,
) -> None:
    rows = classify.format_table(report).splitlines()[3:]
    assert [row.split()[:2] for row in rows] == [
        [kind, classifier]
        for kind in classify.FEATURES
        for classifier in classify.CLASSIFIERS
    ]


def test_the_hidden_layer_finds_concepts_a_linear_model_cannot(
    flipped: tuple[classify.Report, list[dict[str, float]]],
) -> None:
    report, _ = flipped
    accuracy = {
        (r.repetitions_averaged, r.features, r.classifier): r.validation_accuracy
        for r in report.results
    }
    for features in ("raw", "pca"):
        assert accuracy[1, features, "mlp"] > 0.8
        assert accuracy[1, features, "softmax"] < 0.4


def test_every_network_setting_is_fitted(
    flipped: tuple[classify.Report, list[dict[str, float]]],
) -> None:
    _, fits = flipped
    settings = {(fit["hidden"], fit["reg"]) for fit in fits}
    assert settings == {(4, 0.01), (4, 1.0), (16, 0.01), (16, 1.0)}
    assert {(fit["seed"], fit["n_classes"]) for fit in fits} == {(0, 6)}
    # Per averaging: 4 settings each for raw and windows and 8 for pca, in
    # 4 folds, then one refit per feature set.
    assert len(fits) == 2 * ((4 + 4 + 8) * 4 + 3)


def test_averaging_repetitions_helps_a_weak_signal() -> None:
    weak = run(synthetic(0.3, 0.0), CONFIG, sfreq_hz=100, subject=1)
    accuracy = {
        (r.repetitions_averaged, r.features, r.classifier): r.validation_accuracy
        for r in weak.results
    }
    for features in ("raw", "pca"):
        for classifier in classify.CLASSIFIERS:
            assert accuracy[4, features, classifier] > accuracy[1, features, classifier]


def test_validation_images_never_influence_a_choice(report: classify.Report) -> None:
    data = synthetic(1.0, 0.0)
    held_out = concept_split(
        data.image_ids, data.concepts, n_concepts=6, n_validation=2, seed=0
    ).validation_rows
    eeg = data.eeg.copy()
    eeg[held_out] = np.random.default_rng(9).standard_normal(eeg[held_out].shape)
    scrambled = run(replace(data, eeg=eeg), CONFIG, sfreq_hz=100, subject=1)
    for before, after in zip(report.results, scrambled.results, strict=True):
        assert (before.setting, before.cv_accuracy) == (
            after.setting,
            after.cv_accuracy,
        )
    assert [r.validation_accuracy for r in scrambled.results] != [
        r.validation_accuracy for r in report.results
    ]


def test_cross_validation_never_fits_on_a_held_out_image() -> None:
    # Only the image, not its concept, leaves a trace: if a held-out image's
    # other repetitions were fitted, its nearest neighbor would give it away.
    leaky = run(synthetic(0.0, 3.0), CONFIG, sfreq_hz=100, subject=1)
    for result in leaky.results:
        assert result.cv_accuracy < 0.4


def test_a_run_is_reproducible(report: classify.Report) -> None:
    again = run(synthetic(1.0, 0.0), CONFIG, sfreq_hz=100, subject=1)
    assert asdict(again) == asdict(report)


def test_candidate_settings_cross_the_grids() -> None:
    assert candidate_settings("softmax", "raw", CONFIG) == [
        {"reg": 0.01},
        {"reg": 1.0},
    ]
    assert candidate_settings("mlp", "windows", CONFIG) == [
        {"hidden": 4.0, "reg": 0.01},
        {"hidden": 4.0, "reg": 1.0},
        {"hidden": 16.0, "reg": 0.01},
        {"hidden": 16.0, "reg": 1.0},
    ]
    assert candidate_settings("knn-l2", "pca", CONFIG) == [
        {"n_components": 2.0, "k": 1.0},
        {"n_components": 2.0, "k": 3.0},
        {"n_components": 8.0, "k": 1.0},
        {"n_components": 8.0, "k": 3.0},
    ]


def test_pca_settings_keep_the_strongest_components() -> None:
    fit, other = np.arange(12.0).reshape(3, 4), np.arange(8.0).reshape(2, 4)
    kept = leading_columns((fit, other), {"n_components": 2.0, "k": 1.0})
    np.testing.assert_array_equal(kept[0], fit[:, :2])
    np.testing.assert_array_equal(kept[1], other[:, :2])
    unchanged = leading_columns((fit, other), {"reg": 0.1})
    assert unchanged[0] is fit
    assert unchanged[1] is other


@pytest.mark.parametrize("window_ms", [15, 30])
def test_the_window_must_fit_the_samples(window_ms: int) -> None:
    config = CONFIG.model_copy(update={"window_ms": window_ms})
    with pytest.raises(ConfigError, match=f"window_ms: {window_ms} ms must be"):
        run(synthetic(1.0, 0.0), config, sfreq_hz=100, subject=1)


def test_the_command_reads_training_data_and_writes_the_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    requests: list[dict[str, Any]] = []

    def fake_loader(**kwargs: Any) -> EEGSplit:
        requests.append(kwargs)
        return synthetic(1.0, 0.0)

    (tmp_path / "data").mkdir()
    config = tmp_path / "classify_small.yaml"
    config.write_text(CONFIG_YAML, encoding="utf-8")
    manifest = tmp_path / "datasets.lock.yaml"
    manifest.write_text("files: []\n", encoding="utf-8")
    monkeypatch.setenv("EEGDEC_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("EEGDEC_RUNS_ROOT", str(tmp_path / "runs"))
    monkeypatch.setattr(classify, "load_things_eeg2", fake_loader)
    status = classify.main(
        [
            "--subject",
            "1",
            "--config",
            str(config),
            "--data-config",
            str(REPO_ROOT / "configs" / "data" / "things_eeg2.yaml"),
            "--manifest",
            str(manifest),
        ]
    )
    assert status == 0
    assert [r["partition"] for r in requests] == ["training"]
    out_dir = tmp_path / "runs" / "classify_small" / "sub-01"
    assert {p.name for p in out_dir.iterdir()} == {"results.json", "results.txt"}
    output = capsys.readouterr().out
    assert output.startswith(
        "sub-01: 6 concepts, 48 fitting and 12 validation images; chance 16.7%\n"
    )
    assert output.endswith(f"wrote 2 files to {out_dir}\n")
    assert (out_dir / "results.txt").read_text() in output


def test_the_command_reports_config_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tmp_path / "broken.yaml"
    config.write_text(CONFIG_YAML.replace("n_folds: 4", "n_folds: 1"), encoding="utf-8")
    assert classify.main(["--subject", "1", "--config", str(config)]) == 1
    assert "n_folds: Input should be greater than or equal to 2" in (
        capsys.readouterr().err
    )
