"""EEG-to-image decoding: align EEG trials with frozen image embeddings.

This package holds the reusable code of the project: data loading, EEG
encoders, training, evaluation and reconstruction. The version is read from
the installed package metadata, so pyproject.toml is its single source.
"""

from importlib.metadata import version

__all__ = ["__version__"]

__version__ = version("eegdec")
