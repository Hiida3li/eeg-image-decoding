"""Tests for masked patch pretraining and contrastive runs that start from it."""

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from eegdec import cli
from eegdec import image_embeddings as embeddings
from eegdec.cli import main
from eegdec.config import ConfigError, load_config
from eegdec.contrastive import (
    TRUNK_FILE,
    ContrastiveConfig,
    build_encoder,
    evaluate_run,
    hold_out_concepts,
    input_statistics,
    read_trunk,
    start_from_trunk,
    train_contrastive,
)
from eegdec.data.things_eeg2 import EEGSplit
from eegdec.encoders import TransformerEncoder
from eegdec.pretrain import (
    REPORT,
    MaskedPatchModel,
    PretrainConfig,
    hidden_tokens,
    pretrain_masked,
    pretraining_data,
)

CPU = torch.device("cpu")
REPO_ROOT = Path(__file__).resolve().parents[1]
# Laid out like the THINGS-EEG2 training partition: 10 images per concept.
CONCEPTS = [f"{c:05d}_concept{c}" for c in range(1, 31) for _ in range(10)]
IMAGE_IDS = [f"{concept}/image_{i % 10:02d}.jpg" for i, concept in enumerate(CONCEPTS)]
FloatArray = np.ndarray[Any, np.dtype[np.float32]]

# Small enough for 3 channels x 8 time points: four patches, two hidden.
SMALL = PretrainConfig(
    seed=0,
    validation_concepts=5,
    subjects=(1, 8),
    check_concepts=5,
    mask_ratio=0.5,
    patch=2,
    width=16,
    depth=1,
    heads=2,
    dropout=0.0,
    batch_size=64,
    epochs=10,
    learning_rate=0.003,
    weight_decay=0.001,
)


def split_of(eeg: np.ndarray[Any, np.dtype[np.float64]]) -> EEGSplit:
    return EEGSplit(
        eeg=eeg.astype(np.float32),
        image_ids=tuple(IMAGE_IDS),
        concepts=tuple(CONCEPTS),
        channels=("O1", "Oz", "O2"),
        times_s=np.arange(eeg.shape[-1]) / 100,
    )


def wave_split(seed: int, offset: float = 0.0, gain: float = 1.0) -> EEGSplit:
    """30 concepts x 10 images x 4 repetitions of one slow wave per trial.

    Each trial is a sine wave of random phase and amplitude over 8 time
    points, mixed into 3 channels, so its visible patches predict its hidden
    ones. `offset` and `gain` make participants differ in scale.
    """
    rng = np.random.default_rng(seed)
    phase = rng.uniform(0, 2 * np.pi, size=(300, 4, 1, 1))
    amplitude = rng.uniform(0.5, 1.5, size=(300, 4, 1, 1))
    mixing = np.array([1.0, -0.5, 0.8])[None, None, :, None]
    times = np.arange(8)[None, None, None, :]
    wave = amplitude * mixing * np.sin(2 * np.pi * times / 8 + phase)
    noise = 0.05 * rng.normal(size=(300, 4, 3, 8))
    return split_of(offset + gain * (wave + noise))


def noise_split(seed: int) -> EEGSplit:
    """EEG without any structure: nothing hidden can be inferred from the rest."""
    return split_of(np.random.default_rng(seed).normal(size=(300, 4, 3, 8)))


def model(seed: int = 0) -> MaskedPatchModel:
    torch.manual_seed(seed)
    return MaskedPatchModel(3, 8, SMALL).eval()


def test_the_shipped_configs_pretrain_and_start_from_the_same_trunk() -> None:
    masked = load_config(
        REPO_ROOT / "configs" / "pretrain" / "masked.yaml", PretrainConfig
    )
    assert masked.subjects == (1, 8)
    assert (masked.mask_ratio, masked.check_concepts, masked.epochs) == (0.5, 100, 50)
    contrastive = REPO_ROOT / "configs" / "contrastive"
    scratch = load_config(contrastive / "transformer.yaml", ContrastiveConfig)
    pretrained = load_config(
        contrastive / "transformer-pretrained.yaml", ContrastiveConfig
    )
    # Only the starting weights differ from the run trained from scratch.
    assert pretrained.model_dump(exclude_defaults=True) == scratch.model_dump(
        exclude_defaults=True
    ) | {"pretrained": "masked"}
    for name in ("seed", "validation_concepts", "patch", "width", "depth", "heads"):
        assert getattr(masked, name) == getattr(pretrained, name), name


@pytest.mark.parametrize(
    "change",
    [{"mask_ratio": 0.0}, {"mask_ratio": 1.0}, {"subjects": []}, {"subjects": [1, 1]}],
)
def test_the_config_rejects_impossible_settings(change: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        PretrainConfig.model_validate(SMALL.model_dump() | change)


def test_masks_hide_the_same_number_of_patches_in_every_trial() -> None:
    hidden = hidden_tokens(500, 10, 4, torch.Generator().manual_seed(0))
    assert hidden.shape == (500, 10)
    assert (hidden.sum(dim=1) == 4).all()
    # Every patch is hidden in some trials and the trials differ.
    assert hidden.any(dim=0).all()
    assert len({tuple(row.tolist()) for row in hidden}) > 100


def test_hidden_patches_never_reach_the_encoder() -> None:
    net = model()
    eeg = torch.randn(6, 3, 8)
    hidden = hidden_tokens(6, 4, 2, torch.Generator().manual_seed(1))
    patches = net.encoder.patches(eeg)
    reconstruction = net.reconstruct(eeg, hidden)
    # Changing what lies under the hidden patches changes nothing decoded...
    changed = patches.clone()
    changed[hidden] = 100.0
    eeg_changed = changed.reshape(6, 4, 3, 2).permute(0, 2, 1, 3).reshape(6, 3, 8)
    torch.testing.assert_close(net.encoder.patches(eeg_changed), changed)
    torch.testing.assert_close(net.reconstruct(eeg_changed, hidden), reconstruction)
    # ...while a visible patch reaches every decoded patch.
    seen = patches.clone()
    seen[~hidden] += 1.0
    eeg_seen = seen.reshape(6, 4, 3, 2).permute(0, 2, 1, 3).reshape(6, 3, 8)
    moved = (net.reconstruct(eeg_seen, hidden) - reconstruction).abs().amax(dim=2)
    assert (moved > 1e-4).all()


def test_the_loss_counts_the_hidden_patches_only() -> None:
    net = model()
    torch.nn.init.zeros_(net.decoder.weight)
    torch.nn.init.zeros_(net.decoder.bias)
    eeg = torch.randn(6, 3, 8)
    hidden = hidden_tokens(6, 4, 2, torch.Generator().manual_seed(1))
    patches = net.encoder.patches(eeg)
    # A decoder of zeros reconstructs every patch as zero.
    torch.testing.assert_close(net(eeg, hidden), patches[hidden].pow(2).mean())
    louder = patches.clone()
    louder[~hidden] *= 10
    eeg_louder = louder.reshape(6, 4, 3, 2).permute(0, 2, 1, 3).reshape(6, 3, 8)
    torch.testing.assert_close(net(eeg_louder, hidden), net(eeg, hidden))


def test_pretraining_leaves_out_the_validation_and_check_concepts() -> None:
    splits = [wave_split(0), wave_split(1)]
    data = pretraining_data(splits, SMALL)
    contrastive = hold_out_concepts(IMAGE_IDS, CONCEPTS, n_concepts=5, seed=0)
    assert data.validation_concepts == contrastive.concepts
    assert len(data.check_concepts) == 5
    assert not set(data.check_concepts) & set(data.validation_concepts)
    # 20 concepts x 10 images x 4 repetitions, for each of two participants.
    assert data.fit.shape == (1600, 3, 8)
    assert data.check.shape == (400, 3, 8)
    assert data.fit.dtype == data.check.dtype == np.float32


def test_each_participant_is_standardized_with_its_own_fitting_trials() -> None:
    splits = [wave_split(0), wave_split(1, offset=5.0, gain=3.0)]
    data = pretraining_data(splits, SMALL)
    left_out = set(data.validation_concepts) | set(data.check_concepts)
    fit_rows = [row for row, c in enumerate(CONCEPTS) if c not in left_out]
    check_rows = [row for row, c in enumerate(CONCEPTS) if c in data.check_concepts]
    for index, split in enumerate(splits):
        mean, scale = input_statistics(split.eeg[fit_rows])
        for rows, trials in ((fit_rows, data.fit), (check_rows, data.check)):
            expected = (split.eeg[rows] - mean.numpy()) / scale.numpy()
            share = len(trials) // 2
            mine = trials[index * share : (index + 1) * share]
            np.testing.assert_allclose(
                mine, expected.reshape(-1, 3, 8), rtol=1e-6, atol=1e-6
            )
    np.testing.assert_allclose(data.fit[:800].mean(axis=0), 0, atol=1e-5)
    np.testing.assert_allclose(data.fit[800:].std(axis=0), 1, rtol=1e-4)


def test_participants_must_have_seen_the_same_images() -> None:
    other = wave_split(1)
    shuffled = EEGSplit(
        eeg=other.eeg,
        image_ids=other.image_ids[::-1],
        concepts=other.concepts[::-1],
        channels=other.channels,
        times_s=other.times_s,
    )
    with pytest.raises(ValueError, match="differ in images"):
        pretraining_data([wave_split(0), shuffled], SMALL)


def test_pretraining_learns_to_reconstruct_and_writes_the_trunk(tmp_path: Path) -> None:
    lines: list[str] = []
    splits = [wave_split(0), wave_split(1, offset=5.0, gain=3.0)]
    report = pretrain_masked(
        splits, SMALL, run_dir=tmp_path / "run", device=CPU, log=lines.append
    )
    last = report["epochs"][-1]
    assert 0.9 < report["zero_loss"] < 1.1
    assert last["check_loss"] < 0.5 * report["zero_loss"]
    assert len(report["epochs"]) == len(lines) == 10
    assert re.fullmatch(
        r"epoch 10/10: loss \d\.\d{3}, check loss \d\.\d{3} against \d\.\d{3} "
        r"for zero, \d+ s",
        lines[-1],
    )
    assert (report["fit_trials"], report["check_trials"]) == (1600, 400)
    assert (report["patches"], report["hidden_patches"]) == (4, 2)
    written = json.loads((tmp_path / "run" / REPORT).read_text(encoding="utf-8"))
    assert written == json.loads(json.dumps(report))
    state = torch.load(tmp_path / "run" / TRUNK_FILE, weights_only=True)
    assert state["settings"] == {"patch": 2, "width": 16, "depth": 1, "heads": 2}
    assert set(state["unseen_concepts"]) == set(report["validation_concepts"]) | set(
        report["check_concepts"]
    )
    names = {name.split(".")[0] for name in state["weights"]}
    assert names == {"embed", "position", "blocks", "norm"}


def test_noise_cannot_be_reconstructed(tmp_path: Path) -> None:
    # Only a leak of the hidden patches could beat predicting zero here.
    report = pretrain_masked(
        [noise_split(0), noise_split(1)],
        SMALL,
        run_dir=tmp_path / "run",
        device=CPU,
        log=lambda _: None,
    )
    assert report["epochs"][-1]["check_loss"] > 0.95 * report["zero_loss"]


def test_pretraining_repeats_from_the_same_seed(tmp_path: Path) -> None:
    config = SMALL.model_copy(update={"epochs": 2})
    splits = [wave_split(0), wave_split(1)]
    runs = [
        pretrain_masked(
            splits, config, run_dir=tmp_path / name, device=CPU, log=lambda _: None
        )
        for name in ("a", "b")
    ]
    losses = [[r["check_loss"] for r in run["epochs"]] for run in runs]
    assert losses[0] == losses[1]
    trunks = [read_trunk(tmp_path / name / TRUNK_FILE) for name in ("a", "b")]
    for name, tensor in trunks[0].weights.items():
        torch.testing.assert_close(trunks[1].weights[name], tensor, rtol=0, atol=0)


def test_the_check_loss_hides_the_same_patches_every_epoch(tmp_path: Path) -> None:
    # Weights that barely move: only a change of mask could move the check loss.
    config = SMALL.model_copy(update={"epochs": 3, "learning_rate": 1e-12})
    report = pretrain_masked(
        [wave_split(0), wave_split(1)],
        config,
        run_dir=tmp_path / "run",
        device=CPU,
        log=lambda _: None,
    )
    losses = [record["check_loss"] for record in report["epochs"]]
    assert losses == pytest.approx([losses[0]] * 3, abs=1e-6)


def test_a_trunk_is_never_replaced(tmp_path: Path) -> None:
    config = SMALL.model_copy(update={"epochs": 1})
    splits = [wave_split(0), wave_split(1)]
    run_dir = tmp_path / "run"
    pretrain_masked(splits, config, run_dir=run_dir, device=CPU, log=lambda _: None)
    before = (run_dir / TRUNK_FILE).read_bytes()
    with pytest.raises(ConfigError, match="already holds a pretrained trunk"):
        pretrain_masked(splits, config, run_dir=run_dir, device=CPU, log=lambda _: None)
    assert (run_dir / TRUNK_FILE).read_bytes() == before


def test_a_mask_must_hide_a_patch_and_leave_one(tmp_path: Path) -> None:
    for ratio in (0.1, 0.9):
        config = SMALL.model_copy(update={"mask_ratio": ratio, "epochs": 1})
        with pytest.raises(ConfigError, match="at least one must be hidden"):
            pretrain_masked(
                [wave_split(0), wave_split(1)],
                config,
                run_dir=tmp_path / str(ratio),
                device=CPU,
                log=lambda _: None,
            )


# The contrastive side: a Transformer for 3 channels x 4 time points.
TRANSFORMER = ContrastiveConfig(
    seed=0,
    validation_concepts=5,
    dropout=0.1,
    batch_size=16,
    epochs=4,
    learning_rate=0.003,
    weight_decay=0.001,
    encoder="transformer",
    patch=2,
    width=16,
    depth=1,
    heads=2,
    pretrained="small",
)


def learnable_split() -> tuple[EEGSplit, FloatArray]:
    """EEG that encodes its image's vector, as in the contrastive tests."""
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(300, 8))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    signal = vectors @ rng.normal(size=(8, 12))
    eeg = signal[:, None, :] + 0.5 * rng.normal(size=(300, 4, 12))
    return split_of(eeg.reshape(300, 4, 3, 4)), vectors.astype(np.float32)


def pretrained_trunk(run_dir: Path, **changes: Any) -> Path:
    """A trunk pretrained on the learnable EEG, shaped for TRANSFORMER."""
    split, _ = learnable_split()
    config = SMALL.model_copy(update={"epochs": 1} | changes)
    pretrain_masked(
        [split, split], config, run_dir=run_dir, device=CPU, log=lambda _: None
    )
    return run_dir / TRUNK_FILE


def test_pretrained_belongs_to_the_transformer() -> None:
    mlp = {"encoder": "mlp", "hidden": 16, "patch": 10, "width": 128, "depth": 4}
    with pytest.raises(ValidationError, match="settings of transformer, not of mlp"):
        ContrastiveConfig.model_validate(TRANSFORMER.model_dump() | mlp | {"heads": 4})
    with pytest.raises(ValidationError, match="pattern"):
        ContrastiveConfig.model_validate(
            TRANSFORMER.model_dump() | {"pretrained": "../elsewhere"}
        )


def test_a_run_starts_from_the_trunk_and_keeps_its_own_standardization(
    tmp_path: Path,
) -> None:
    trunk = read_trunk(pretrained_trunk(tmp_path / "small"))
    mean, scale = torch.randn(3, 4), torch.rand(3, 4) + 0.5
    torch.manual_seed(0)
    encoder = build_encoder(TRANSFORMER, mean, scale, dim=8)
    assert isinstance(encoder, TransformerEncoder)
    head = encoder.head.weight.detach().clone()
    holdout = hold_out_concepts(IMAGE_IDS, CONCEPTS, n_concepts=5, seed=0)
    start_from_trunk(encoder, trunk, TRANSFORMER, holdout.concepts)
    for name, tensor in trunk.weights.items():
        torch.testing.assert_close(encoder.state_dict()[name], tensor)
    torch.testing.assert_close(encoder.mean, mean)
    torch.testing.assert_close(encoder.scale, scale)
    torch.testing.assert_close(encoder.head.weight, head)


def test_a_trunk_of_another_shape_or_that_saw_held_out_concepts_is_refused(
    tmp_path: Path,
) -> None:
    trunk = read_trunk(pretrained_trunk(tmp_path / "small"))
    encoder = build_encoder(TRANSFORMER, torch.zeros(3, 4), torch.ones(3, 4), dim=8)
    assert isinstance(encoder, TransformerEncoder)
    wider = TRANSFORMER.model_copy(update={"width": 32})
    with pytest.raises(ConfigError, match="pretrained as"):
        start_from_trunk(
            build_encoder(wider, torch.zeros(3, 4), torch.ones(3, 4), dim=8),
            trunk,
            wider,
            [],
        )
    # Validation chosen with another seed holds out concepts the trunk saw.
    other = hold_out_concepts(IMAGE_IDS, CONCEPTS, n_concepts=5, seed=1)
    with pytest.raises(ConfigError, match=r"pretrained on [1-5] of the concepts"):
        start_from_trunk(encoder, trunk, TRANSFORMER, other.concepts)
    with pytest.raises(ValueError, match="the trunk lacks"):
        encoder.load_trunk({})
    with pytest.raises(ConfigError, match="no pretrained trunk"):
        read_trunk(tmp_path / "missing" / TRUNK_FILE)


def test_a_pretrained_run_learns_records_its_trunk_and_scores(tmp_path: Path) -> None:
    split, vectors = learnable_split()
    trunk_path = pretrained_trunk(tmp_path / "small")
    lines: list[str] = []
    result = train_contrastive(
        split,
        vectors,
        TRANSFORMER,
        run_dir=tmp_path / "a",
        device=CPU,
        log=lines.append,
        trunk_path=trunk_path,
    )
    assert result.best["top1"] >= 0.6, "the encoder should beat 20% chance"
    assert lines[0] == f"starting from the pretrained trunk {trunk_path}"
    history = json.loads((tmp_path / "a" / "history.json").read_text(encoding="utf-8"))
    assert history["config"]["pretrained"] == "small"
    assert history["pretrained_trunk_sha256"] == read_trunk(trunk_path).sha256
    holdout = hold_out_concepts(IMAGE_IDS, CONCEPTS, n_concepts=5, seed=0)
    rows = holdout.draws[0]
    test_split = EEGSplit(
        eeg=split.eeg[rows],
        image_ids=tuple(split.image_ids[row] for row in rows),
        concepts=tuple(split.concepts[row] for row in rows),
        channels=split.channels,
        times_s=split.times_s,
    )
    report = evaluate_run(
        tmp_path / "a", test_split, vectors[rows], TRANSFORMER, device=CPU
    )
    assert report["config"]["pretrained"] == "small"
    with pytest.raises(ValueError, match="exactly when the config is pretrained"):
        train_contrastive(
            split, vectors, TRANSFORMER, run_dir=tmp_path / "b", device=CPU, log=print
        )


def test_training_starts_from_the_trunk_weights(tmp_path: Path) -> None:
    split, vectors = learnable_split()
    trunk_path = pretrained_trunk(tmp_path / "small")
    # So small a learning rate that one epoch leaves the weights where they began.
    config = TRANSFORMER.model_copy(update={"epochs": 1, "learning_rate": 1e-9})
    train_contrastive(
        split,
        vectors,
        config,
        run_dir=tmp_path / "run",
        device=CPU,
        log=lambda _: None,
        trunk_path=trunk_path,
    )
    trained = torch.load(tmp_path / "run" / "best.pt", weights_only=True)["encoder"]
    for name, tensor in read_trunk(trunk_path).weights.items():
        torch.testing.assert_close(trained[name], tensor, rtol=0, atol=1e-5)


def test_a_run_never_resumes_from_another_trunk(tmp_path: Path) -> None:
    split, vectors = learnable_split()
    first = pretrained_trunk(tmp_path / "first")
    second = pretrained_trunk(tmp_path / "second", learning_rate=0.01)
    config = TRANSFORMER.model_copy(update={"epochs": 1})
    train_contrastive(
        split,
        vectors,
        config,
        run_dir=tmp_path / "run",
        device=CPU,
        log=lambda _: None,
        trunk_path=first,
    )
    with pytest.raises(ConfigError, match="another pretrained trunk"):
        train_contrastive(
            split,
            vectors,
            config,
            run_dir=tmp_path / "run",
            device=CPU,
            log=lambda _: None,
            trunk_path=second,
        )


def test_the_commands_pretrain_on_training_partitions_and_find_the_trunk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    split, vectors = learnable_split()
    requests: list[tuple[int, str]] = []

    def fake_loader(**kwargs: Any) -> EEGSplit:
        requests.append((kwargs["subject"], kwargs["partition"]))
        return split

    def fake_embeddings(
        cache_root: Path,
        teacher: embeddings.Teacher,
        partition: str,
        image_ids: tuple[str, ...],
    ) -> FloatArray:
        assert partition == "training"
        return vectors

    (tmp_path / "data").mkdir()
    manifest = tmp_path / "datasets.lock.yaml"
    manifest.write_text("files: []\n", encoding="utf-8")
    pretraining = tmp_path / "small.yaml"
    settings = SMALL.model_copy(update={"epochs": 2}).model_dump(mode="json")
    pretraining.write_text(json.dumps(settings), encoding="utf-8")
    contrastive = tmp_path / "from-small.yaml"
    contrastive.write_text(json.dumps(TRANSFORMER.model_dump(mode="json")))
    monkeypatch.setenv("EEGDEC_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("EEGDEC_RUNS_ROOT", str(tmp_path / "runs"))
    monkeypatch.setattr(cli, "load_things_eeg2", fake_loader)
    monkeypatch.setattr(embeddings, "load_embeddings", fake_embeddings)
    common = [
        "--device",
        "cpu",
        "--data-config",
        str(REPO_ROOT / "configs" / "data" / "things_eeg2.yaml"),
        "--manifest",
        str(manifest),
    ]
    train = ["train", "contrastive", "--subject", "1", "--config", str(contrastive)]
    # Before pretraining, the contrastive run cannot find its trunk.
    assert main([*train, *common]) == 1
    trunk_path = tmp_path / "runs" / "pretrain" / "small" / TRUNK_FILE
    assert capsys.readouterr().err.splitlines()[-1] == (
        f"error: no pretrained trunk at {trunk_path}; pretrain it with "
        "`eegdec train pretrain`"
    )
    requests.clear()
    assert main(["train", "pretrain", "--config", str(pretraining), *common]) == 0
    assert requests == [(1, "training"), (8, "training")]
    out, err = capsys.readouterr()
    assert re.fullmatch(
        r"sub-01, sub-08: 1600 trials, 1 of 2 patches hidden; check loss "
        r"\d\.\d{3} against \d\.\d{3} for predicting zero",
        out.splitlines()[0],
    )
    assert out.splitlines()[1] == f"wrote the trunk to {trunk_path.parent}"
    assert err.splitlines()[0].startswith(
        "loaded the training EEG of sub-01, sub-08 in "
    )
    assert main([*train, *common]) == 0
    assert f"starting from the pretrained trunk {trunk_path}" in capsys.readouterr().err
