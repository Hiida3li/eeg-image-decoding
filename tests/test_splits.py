"""Tests for the hash-based concept and image splits."""

import numpy as np
import pytest

from eegdec.data.splits import concept_folds, concept_split, hash_key, select

ITEMS = [f"item{i:03d}" for i in range(100)]
# Laid out like the THINGS-EEG2 training partition: 10 images per concept,
# concept by concept.
CONCEPTS = [f"{c:05d}_concept{c}" for c in range(1, 61) for _ in range(10)]
IMAGE_IDS = [f"{concept}/image_{i % 10:02d}.jpg" for i, concept in enumerate(CONCEPTS)]


def test_hash_keys_are_pinned() -> None:
    # A change of hash would silently change every split, so the values are
    # fixed here.
    assert hash_key(0, "a") == 11381658363930578919
    assert hash_key(1, "a") == 4711607286779601954


def test_select_is_deterministic_and_keeps_input_order() -> None:
    chosen = select(ITEMS, 10, seed=0)
    assert len(chosen) == 10
    assert chosen == select(ITEMS, 10, seed=0)
    assert chosen == [item for item in ITEMS if item in chosen]
    assert set(select(ITEMS[::-1], 10, seed=0)) == set(chosen)


def test_select_depends_on_the_seed() -> None:
    assert set(select(ITEMS, 10, seed=0)) != set(select(ITEMS, 10, seed=1))


def test_selections_are_stable_when_items_change() -> None:
    chosen = set(select(ITEMS, 10, seed=0))
    for new in (f"new{i}" for i in range(20)):
        grown = set(select([*ITEMS, new], 10, seed=0))
        assert len(chosen - grown) <= 1
    unchosen = next(item for item in ITEMS if item not in chosen)
    shrunk = [item for item in ITEMS if item != unchosen]
    assert set(select(shrunk, 10, seed=0)) == chosen


@pytest.mark.parametrize(
    ("items", "n", "message"),
    [
        (["a", "b", "a"], 1, "items must be unique"),
        (["a", "b"], 3, "cannot select 3 of 2 items"),
        (["a", "b"], -1, "cannot select -1 of 2 items"),
    ],
)
def test_select_rejects_bad_requests(items: list[str], n: int, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        select(items, n, seed=0)


def test_concept_split_holds_out_images_of_each_chosen_concept() -> None:
    split = concept_split(IMAGE_IDS, CONCEPTS, n_concepts=50, n_validation=2, seed=0)
    assert len(split.concepts) == 50
    assert list(split.concepts) == sorted(split.concepts)
    assert (split.fit_rows.size, split.validation_rows.size) == (400, 100)
    assert np.intersect1d(split.fit_rows, split.validation_rows).size == 0
    assert np.all(np.bincount(split.fit_labels) == 8)
    assert np.all(np.bincount(split.validation_labels) == 2)
    for rows, labels in [
        (split.fit_rows, split.fit_labels),
        (split.validation_rows, split.validation_labels),
    ]:
        assert np.all(np.diff(rows) > 0)
        assert [CONCEPTS[r] for r in rows] == [split.concepts[k] for k in labels]
    # Chosen by hash, the held-out images sit at varying places within their
    # concepts rather than always first or last.
    held_out_names = {IMAGE_IDS[r].split("/")[1] for r in split.validation_rows}
    assert len(held_out_names) > 5


def test_validation_images_do_not_depend_on_other_concepts() -> None:
    def held_out(n_rows: int) -> dict[str, set[str]]:
        n_concepts = n_rows // 10
        split = concept_split(
            IMAGE_IDS[:n_rows],
            CONCEPTS[:n_rows],
            n_concepts=n_concepts,
            n_validation=2,
            seed=0,
        )
        images: dict[str, set[str]] = {}
        for row in split.validation_rows:
            images.setdefault(CONCEPTS[row], set()).add(IMAGE_IDS[row])
        return images

    small, large = held_out(300), held_out(600)
    assert small == {concept: large[concept] for concept in small}


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n_concepts": 61, "n_validation": 2}, "cannot select 61 of 60 items"),
        ({"n_concepts": 5, "n_validation": 10}, "has 10 images; holding out 10"),
    ],
)
def test_concept_split_rejects_impossible_requests(
    kwargs: dict[str, int], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        concept_split(IMAGE_IDS, CONCEPTS, seed=0, **kwargs)


def test_concept_split_needs_one_concept_per_image() -> None:
    with pytest.raises(ValueError, match="600 image ids but 599 concepts"):
        concept_split(IMAGE_IDS, CONCEPTS[:-1], n_concepts=5, n_validation=2, seed=0)


def test_folds_spread_each_concept_evenly() -> None:
    folds = concept_folds(IMAGE_IDS, CONCEPTS, n_folds=5, seed=0)
    for concept in set(CONCEPTS):
        rows = [r for r, c in enumerate(CONCEPTS) if c == concept]
        assert sorted(np.bincount(folds[rows], minlength=5)) == [2] * 5
    assert (
        folds.tolist() == concept_folds(IMAGE_IDS, CONCEPTS, n_folds=5, seed=0).tolist()
    )
    assert (
        folds.tolist() != concept_folds(IMAGE_IDS, CONCEPTS, n_folds=5, seed=1).tolist()
    )


def test_a_fold_depends_only_on_its_own_concept() -> None:
    all_folds = concept_folds(IMAGE_IDS, CONCEPTS, n_folds=5, seed=0)
    first_ten = concept_folds(IMAGE_IDS[:100], CONCEPTS[:100], n_folds=5, seed=0)
    assert all_folds[:100].tolist() == first_ten.tolist()


def test_folds_are_not_positions_within_the_concept() -> None:
    folds = concept_folds(IMAGE_IDS, CONCEPTS, n_folds=5, seed=0)
    by_position = (np.arange(len(IMAGE_IDS)) % 10) % 5
    assert folds.tolist() != by_position.tolist()


@pytest.mark.parametrize(
    ("n_folds", "message"),
    [(1, "n_folds must be at least 2, got 1"), (11, "has 10 images, fewer than 11")],
)
def test_folds_reject_impossible_requests(n_folds: int, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        concept_folds(IMAGE_IDS, CONCEPTS, n_folds=n_folds, seed=0)
