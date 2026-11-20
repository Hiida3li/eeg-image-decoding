"""Deterministic splits of concepts and images, derived from hashes.

An item's key is the SHA-256 of "<seed>:<id>", so it depends only on the seed
and on the item itself, never on global random state or on the other items.
Choosing the items with the smallest keys keeps selections stable: adding an
item displaces at most one chosen item, and removing an unchosen item changes
nothing.
"""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt


def hash_key(seed: int, item: str) -> int:
    """Key of `item` under `seed`: the first 8 bytes of a SHA-256 digest."""
    digest = hashlib.sha256(f"{seed}:{item}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def select(items: Sequence[str], n: int, *, seed: int) -> list[str]:
    """The `n` items with the smallest keys, in their original order."""
    if len(set(items)) != len(items):
        raise ValueError("items must be unique")
    if not 0 <= n <= len(items):
        raise ValueError(f"cannot select {n} of {len(items)} items")
    # The id breaks ties, so the result never depends on the input order.
    ranked = sorted(items, key=lambda item: (hash_key(seed, item), item))
    chosen = set(ranked[:n])
    return [item for item in items if item in chosen]


@dataclass(frozen=True)
class ConceptSplit:
    """Rows of a partition for classifying a subset of its concepts.

    `concepts` holds the chosen concepts in sorted order, and a row's label is
    the index of its concept there. Each chosen concept gives the same number
    of images to validation; all its other images are for fitting. Rows are in
    ascending order.
    """

    concepts: tuple[str, ...]
    fit_rows: npt.NDArray[np.intp]
    fit_labels: npt.NDArray[np.intp]
    validation_rows: npt.NDArray[np.intp]
    validation_labels: npt.NDArray[np.intp]


def concept_split(
    image_ids: Sequence[str],
    concepts: Sequence[str],
    *,
    n_concepts: int,
    n_validation: int,
    seed: int,
) -> ConceptSplit:
    """Choose `n_concepts` concepts and hold out `n_validation` images of each.

    `image_ids[i]` and `concepts[i]` describe row i of the partition. Concepts
    are chosen by their own keys and validation images by theirs, so a
    concept's validation images do not depend on which other concepts exist.
    """
    if len(image_ids) != len(concepts):
        raise ValueError(
            f"{len(image_ids)} image ids but {len(concepts)} concepts; "
            "both must describe the same rows"
        )
    rows_of: dict[str, list[int]] = {}
    for row, concept in enumerate(concepts):
        rows_of.setdefault(concept, []).append(row)

    chosen = sorted(select(list(rows_of), n_concepts, seed=seed))
    fit: list[tuple[int, int]] = []
    validation: list[tuple[int, int]] = []
    for label, concept in enumerate(chosen):
        rows = rows_of[concept]
        if len(rows) <= n_validation:
            raise ValueError(
                f"concept {concept} has {len(rows)} images; holding out "
                f"{n_validation} would leave none for fitting"
            )
        held_out = set(select([image_ids[r] for r in rows], n_validation, seed=seed))
        for row in rows:
            (validation if image_ids[row] in held_out else fit).append((row, label))

    fit_rows, fit_labels = _columns(sorted(fit))
    validation_rows, validation_labels = _columns(sorted(validation))
    return ConceptSplit(
        concepts=tuple(chosen),
        fit_rows=fit_rows,
        fit_labels=fit_labels,
        validation_rows=validation_rows,
        validation_labels=validation_labels,
    )


def concept_folds(
    image_ids: Sequence[str],
    concepts: Sequence[str],
    *,
    n_folds: int,
    seed: int,
) -> npt.NDArray[np.intp]:
    """Cross-validation fold of every row, balanced within each concept.

    Within a concept, images are ranked by their keys and dealt to the folds in
    turn, so each concept spreads its images evenly and every fold holds every
    concept. A row's fold depends only on the images of its own concept.
    """
    if len(image_ids) != len(concepts):
        raise ValueError(
            f"{len(image_ids)} image ids but {len(concepts)} concepts; "
            "both must describe the same rows"
        )
    if n_folds < 2:
        raise ValueError(f"n_folds must be at least 2, got {n_folds}")
    rows_of: dict[str, list[int]] = {}
    for row, concept in enumerate(concepts):
        rows_of.setdefault(concept, []).append(row)
    folds = np.empty(len(image_ids), dtype=np.intp)
    for concept, rows in rows_of.items():
        if len(rows) < n_folds:
            raise ValueError(
                f"concept {concept} has {len(rows)} images, fewer than {n_folds} folds"
            )
        ids = [image_ids[r] for r in rows]
        ranked = sorted(ids, key=lambda image: (hash_key(seed, image), image))
        fold_of = {image: rank % n_folds for rank, image in enumerate(ranked)}
        for row in rows:
            folds[row] = fold_of[image_ids[row]]
    return folds


def _columns(
    pairs: list[tuple[int, int]],
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]:
    table = np.array(pairs, dtype=np.intp).reshape(-1, 2)
    return table[:, 0].copy(), table[:, 1].copy()
