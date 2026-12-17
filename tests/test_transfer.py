"""Tests for encoders across participants: transfer and pooled training.

The participants here are synthetic. Each one's EEG is a linear mixture of
its image's vector plus noise; participants differ in the mixture, or only in
the gain and offset of every channel and time point.
"""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from eegdec import cli
from eegdec import image_embeddings as embeddings
from eegdec.cli import main
from eegdec.contrastive import (
    ContrastiveConfig,
    hold_out_concepts,
    input_statistics,
    load_best_encoder,
    train_contrastive,
)
from eegdec.data.things_eeg2 import EEGSplit
from eegdec.reconstruct import decode, identification
from eegdec.transfer import (
    fit_statistics,
    pool,
    pooled_name,
    pooled_scores,
    standardize,
    subject_name,
    transfer_scores,
    use_statistics,
)

CPU = torch.device("cpu")
REPO_ROOT = Path(__file__).resolve().parents[1]
FloatArray = np.ndarray[Any, np.dtype[np.float32]]
DIM = 8

CONCEPTS = [f"{c:05d}_concept{c}" for c in range(1, 31) for _ in range(10)]
TRAINING_IDS = [f"{c}/image_{i % 10:02d}.jpg" for i, c in enumerate(CONCEPTS)]
TEST_IDS = [f"{c:05d}_seen{c}/seen{c}_01.jpg" for c in range(1, 21)]


def unit(vectors: np.ndarray[Any, Any]) -> FloatArray:
    scaled: FloatArray = (
        vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    ).astype(np.float32)
    return scaled


VECTORS = {
    "training": unit(np.random.default_rng(0).normal(size=(len(TRAINING_IDS), DIM))),
    "test": unit(np.random.default_rng(1).normal(size=(len(TEST_IDS), DIM))),
}
IDS = {"training": TRAINING_IDS, "test": TEST_IDS}
REPETITIONS = {"training": 4, "test": 6}
MIXING = np.random.default_rng(42).normal(size=(DIM, 12))
# Participant 8 mixes the vectors in a related but different way.
OTHER_MIXING = MIXING + 0.6 * np.random.default_rng(43).normal(size=(DIM, 12))
GAIN = np.random.default_rng(44).uniform(0.2, 5.0, size=(3, 4))
OFFSET = np.random.default_rng(45).normal(scale=3.0, size=(3, 4))


def participant(
    partition: str,
    seed: int,
    *,
    mixing: np.ndarray[Any, Any] = MIXING,
    gain: Any = 1.0,
    offset: Any = 0.0,
) -> EEGSplit:
    """A participant's EEG for the shared images of a partition."""
    image_ids, n_repetitions = IDS[partition], REPETITIONS[partition]
    rng = np.random.default_rng([seed, len(image_ids)])
    signal = VECTORS[partition] @ mixing
    noise = rng.normal(size=(len(image_ids), n_repetitions, 12))
    eeg = (signal[:, None, :] + 0.5 * noise).reshape(-1, n_repetitions, 3, 4)
    return EEGSplit(
        eeg=(eeg * gain + offset).astype(np.float32),
        image_ids=tuple(image_ids),
        concepts=tuple(image_id.split("/")[0] for image_id in image_ids),
        channels=("O1", "Oz", "O2"),
        times_s=np.arange(4) / 100,
    )


def eighth(partition: str) -> EEGSplit:
    """Participant 8: another mixture, recorded with other gains and offsets."""
    return participant(partition, seed=8, mixing=OTHER_MIXING, gain=GAIN, offset=OFFSET)


ENCODER = ContrastiveConfig(
    seed=0,
    validation_concepts=5,
    hidden=32,
    dropout=0.1,
    batch_size=16,
    epochs=4,
    learning_rate=0.003,
    weight_decay=0.001,
)


def quiet(_: str) -> None:
    return None


def own_statistics(split: EEGSplit) -> tuple[torch.Tensor, torch.Tensor]:
    return fit_statistics(split, n_concepts=5, seed=0)


def test_folders_are_named_after_their_participants() -> None:
    assert subject_name(8) == "sub-08"
    assert pooled_name([8, 1]) == "sub-01_sub-08"


def test_statistics_come_from_the_fitting_images_only() -> None:
    split = participant("training", seed=1)
    holdout = hold_out_concepts(TRAINING_IDS, CONCEPTS, n_concepts=5, seed=0)
    expected = input_statistics(split.eeg[holdout.fit_rows])
    # Poison every validation trial: none of them may be read.
    eeg = split.eeg.copy()
    eeg[np.unique(holdout.draws)] = np.nan
    poisoned = EEGSplit(
        eeg=eeg,
        image_ids=split.image_ids,
        concepts=split.concepts,
        channels=split.channels,
        times_s=split.times_s,
    )
    mean, scale = own_statistics(poisoned)
    torch.testing.assert_close(mean, expected[0])
    torch.testing.assert_close(scale, expected[1])
    # Another seed holds out other concepts, so the statistics differ.
    other, _ = fit_statistics(split, n_concepts=5, seed=1)
    assert not torch.allclose(other, mean)


def test_replacing_the_statistics_equals_standardizing_the_input() -> None:
    split = participant("test", seed=1, gain=GAIN, offset=OFFSET)
    statistics = input_statistics(split.eeg)
    plain = nn.Sequential(nn.Flatten(), nn.Linear(12, DIM))

    class Standardized(nn.Module):
        mean: torch.Tensor
        scale: torch.Tensor

        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("mean", torch.zeros(3, 4))
            self.register_buffer("scale", torch.ones(3, 4))
            self.layers = plain

        def forward(self, eeg: torch.Tensor) -> torch.Tensor:
            out: torch.Tensor = self.layers((eeg - self.mean) / self.scale)
            return out

    encoder = Standardized()
    expected = decode(encoder, standardize(split.eeg, statistics), device=CPU)
    use_statistics(encoder, statistics)
    np.testing.assert_allclose(
        decode(encoder, split.eeg, device=CPU), expected, atol=1e-5
    )
    standardized = standardize(split.eeg, statistics)
    assert standardized.dtype == np.float32
    np.testing.assert_allclose(standardized.mean(axis=(0, 1)), 0, atol=1e-5)
    np.testing.assert_allclose(standardized.std(axis=(0, 1)), 1, atol=1e-5)


def test_pooling_adds_participants_as_repetitions_of_the_same_images() -> None:
    first = participant("training", seed=1)
    second = participant("training", seed=8, gain=GAIN, offset=OFFSET)
    statistics = [own_statistics(first), own_statistics(second)]
    pooled = pool([first, second], statistics)
    assert pooled.eeg.shape == (300, 8, 3, 4)
    assert pooled.image_ids == first.image_ids
    assert pooled.concepts == first.concepts
    # Each participant keeps its own standardization: neither dominates.
    np.testing.assert_array_equal(
        pooled.eeg[:, :4], standardize(first.eeg, statistics[0])
    )
    np.testing.assert_array_equal(
        pooled.eeg[:, 4:], standardize(second.eeg, statistics[1])
    )
    assert abs(float(pooled.eeg[:, 4:].mean())) < 0.05


def test_participants_with_other_images_are_not_pooled() -> None:
    first = participant("training", seed=1)
    statistics = own_statistics(first)
    reordered = EEGSplit(
        eeg=first.eeg[::-1].copy(),
        image_ids=first.image_ids[::-1],
        concepts=first.concepts[::-1],
        channels=first.channels,
        times_s=first.times_s,
    )
    with pytest.raises(ValueError, match="must share images"):
        pool([first, reordered], [statistics, statistics])
    # Two images of one concept in the other order: the concepts still agree.
    swapped = EEGSplit(
        eeg=first.eeg,
        image_ids=(first.image_ids[1], first.image_ids[0], *first.image_ids[2:]),
        concepts=first.concepts,
        channels=first.channels,
        times_s=first.times_s,
    )
    with pytest.raises(ValueError, match="must share images"):
        pool([first, swapped], [statistics, statistics])
    with pytest.raises(ValueError, match="at least two participants"):
        pool([first], [statistics])
    with pytest.raises(ValueError, match="one set for each"):
        pool([first, first], [statistics])


def test_own_statistics_recover_a_participant_who_differs_in_scale_only(
    tmp_path: Path,
) -> None:
    training = participant("training", seed=1)
    train_contrastive(
        training,
        VECTORS["training"],
        ENCODER,
        run_dir=tmp_path,
        device=CPU,
        log=quiet,
    )
    encoder, _ = load_best_encoder(tmp_path, ENCODER, dim=DIM, device=CPU)
    test = participant("test", seed=1)
    within = identification(decode(encoder, test.eeg, device=CPU), VECTORS["test"])
    assert within["top1"] >= 0.5
    # The same EEG through other gains and offsets, as another amplifier would
    # give: every statistic of this participant is the first one's, rescaled.
    rescaled_training = participant("training", seed=1, gain=GAIN, offset=OFFSET)
    rescaled_test = participant("test", seed=1, gain=GAIN, offset=OFFSET)
    scores = transfer_scores(
        encoder,
        rescaled_test,
        VECTORS["test"],
        own_statistics(rescaled_training),
        device=CPU,
    )
    assert scores["as_trained"]["top1"] < within["top1"]
    assert scores["own_statistics"]["ranks"] == within["ranks"]


# --- The commands, with two synthetic participants ----------------------------


@pytest.fixture
def commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Participants 1 and 8, an encoder trained on 1, and what was read."""
    asked: dict[str, Any] = {"partitions": []}

    def fake_loader(**kwargs: Any) -> EEGSplit:
        subject, partition = kwargs["subject"], kwargs["partition"]
        asked["partitions"].append((subject, partition))
        return participant(partition, seed=1) if subject == 1 else eighth(partition)

    def fake_embeddings(
        cache_root: Path, teacher: Any, partition: str, image_ids: Sequence[str]
    ) -> FloatArray:
        assert list(image_ids) == IDS[partition]
        return VECTORS[partition]

    runs = tmp_path / "runs"
    train_contrastive(
        participant("training", seed=1),
        VECTORS["training"],
        ENCODER,
        run_dir=runs / "contrastive" / "tiny" / "sub-01",
        device=CPU,
        log=quiet,
    )
    (tmp_path / "data").mkdir()
    config = tmp_path / "tiny.yaml"
    config.write_text(
        json.dumps(ENCODER.model_dump(mode="json", exclude_defaults=True))
    )
    manifest = tmp_path / "datasets.lock.yaml"
    manifest.write_text("files: []\n", encoding="utf-8")
    monkeypatch.setenv("EEGDEC_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("EEGDEC_CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.setenv("EEGDEC_RUNS_ROOT", str(runs))
    monkeypatch.setattr(cli, "load_things_eeg2", fake_loader)
    monkeypatch.setattr(embeddings, "load_embeddings", fake_embeddings)
    asked["options"] = [
        "--config",
        str(config),
        "--device",
        "cpu",
        "--data-config",
        str(REPO_ROOT / "configs" / "data" / "things_eeg2.yaml"),
        "--manifest",
        str(manifest),
    ]
    asked["runs"] = runs
    return asked


def test_an_encoder_scored_on_its_own_participant_is_unchanged_by_their_statistics(
    commands: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    scored = ["evaluate", "transfer", "--encoder-subject", "1", "--subject", "1"]
    assert main([*scored, *commands["options"]]) == 0
    path = commands["runs"] / "transfer" / "tiny" / "sub-01_on_sub-01.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["encoder"]["subject"] == report["subject"] == "sub-01"
    assert report["encoder"]["checkpoint"]["file"] == "best.pt"
    assert report["repetitions_averaged"] == 6
    assert report["image_ids"] == TEST_IDS
    assert report["as_trained"]["top1"] >= 0.5
    assert report["own_statistics"]["ranks"] == report["as_trained"]["ranks"]
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("sub-01 on sub-01, as trained: top-1 ")
    assert out[1].startswith("sub-01 on sub-01, with sub-01's input statistics: ")
    assert out[2] == f"wrote {path}"


def test_transfer_reads_only_the_test_participant(commands: dict[str, Any]) -> None:
    scored = ["evaluate", "transfer", "--encoder-subject", "1", "--subject", "8"]
    assert main([*scored, *commands["options"]]) == 0
    # The test EEG, and the training EEG for the input statistics, of
    # participant 8 only: nothing of participant 1 but the trained encoder.
    assert commands["partitions"] == [(8, "test"), (8, "training")]
    path = commands["runs"] / "transfer" / "tiny" / "sub-01_on_sub-08.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    assert (report["encoder"]["subject"], report["subject"]) == ("sub-01", "sub-08")
    assert report["config"] == ENCODER.model_dump(mode="json")
    # The report holds what the functions give, worked out here on their own.
    encoder, _ = load_best_encoder(
        commands["runs"] / "contrastive" / "tiny" / "sub-01",
        ENCODER,
        dim=DIM,
        device=CPU,
    )
    expected = transfer_scores(
        encoder,
        eighth("test"),
        VECTORS["test"],
        own_statistics(eighth("training")),
        device=CPU,
    )
    assert report["as_trained"]["ranks"] == expected["as_trained"]["ranks"]
    assert report["own_statistics"]["ranks"] == expected["own_statistics"]["ranks"]
    # Another participant's mixture is decoded worse than the encoder's own.
    own = identification(
        decode(
            load_best_encoder(
                commands["runs"] / "contrastive" / "tiny" / "sub-01",
                ENCODER,
                dim=DIM,
                device=CPU,
            )[0],
            participant("test", seed=1).eeg,
            device=CPU,
        ),
        VECTORS["test"],
    )
    assert report["as_trained"]["two_way"] < own["two_way"]


def test_a_pooled_encoder_is_trained_on_both_and_scored_on_each(
    commands: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    commits: list[int] = []
    status = main(
        ["train", "pooled", "--subjects", "8", "1", *commands["options"]],
        after_checkpoint=lambda: commits.append(1),
    )
    assert status == 0
    # Training reads both training partitions and no test partition.
    assert commands["partitions"] == [(1, "training"), (8, "training")]
    assert len(commits) == ENCODER.epochs
    run_dir = commands["runs"] / "pooled" / "tiny" / "sub-01_sub-08"
    assert (run_dir / "best.pt").is_file()
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("sub-01_sub-08: 8 repetitions per image, best epoch ")
    assert out[1] == f"wrote the run to {run_dir}"

    commands["partitions"].clear()
    scored = ["evaluate", "pooled", "--subjects", "1", "8", "--subject", "8"]
    assert main([*scored, *commands["options"]]) == 0
    assert commands["partitions"] == [(8, "test"), (8, "training")]
    path = run_dir / "test_sub-08.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["encoder"]["subjects"] == "sub-01_sub-08"
    assert report["subject"] == "sub-08"
    assert report["image_ids"] == TEST_IDS
    # The pooled encoder saw participant 8, so it decodes them well.
    assert report["test"]["top1"] >= 0.3
    # The test EEG went through participant 8's own standardization, worked
    # out here without the function that the command calls.
    encoder, _ = load_best_encoder(run_dir, ENCODER, dim=DIM, device=CPU)
    test = eighth("test")
    fed = standardize(test.eeg, own_statistics(eighth("training")))
    expected = identification(decode(encoder, fed, device=CPU), VECTORS["test"])
    assert report["test"]["ranks"] == expected["ranks"]
    raw = identification(decode(encoder, test.eeg, device=CPU), VECTORS["test"])
    assert report["test"]["ranks"] != raw["ranks"]
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("sub-01_sub-08 on sub-08: top-1 ")
    assert out[1] == f"wrote {path}"


def test_the_pooled_encoder_is_fed_each_participants_own_standardization(
    commands: dict[str, Any],
) -> None:
    assert main(["train", "pooled", "--subjects", "1", "8", *commands["options"]]) == 0
    run_dir = commands["runs"] / "pooled" / "tiny" / "sub-01_sub-08"
    encoder, _ = load_best_encoder(run_dir, ENCODER, dim=DIM, device=CPU)
    # The pooled EEG was standardized before training, so the encoder's own
    # standardization has nothing left to do.
    assert float(encoder.get_buffer("mean").abs().max()) < 0.05
    assert float((encoder.get_buffer("scale") - 1).abs().max()) < 0.05
    # Skipping a participant's standardization changes what is decoded.
    test = eighth("test")
    own = own_statistics(eighth("training"))
    raw = decode(encoder, test.eeg, device=CPU)
    fed = decode(encoder, standardize(test.eeg, own), device=CPU)
    assert not np.allclose(raw, fed, atol=1e-3)
    scores = pooled_scores(encoder, test, VECTORS["test"], own, device=CPU)
    assert scores == identification(fed, VECTORS["test"])


def test_pooling_needs_two_participants(
    commands: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["train", "pooled", "--subjects", "1", "1", *commands["options"]]) == 1
    assert "--subjects needs at least two participants" in capsys.readouterr().err
    assert commands["partitions"] == []
