"""Tests for embedding storage and verification in the beginner example."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import main


class FakeSentenceTransformer:
    """Return predictable normalized vectors without downloading a model."""

    def __init__(self, model_name: str) -> None:
        assert model_name == main.MODEL_NAME

    def encode(
        self,
        documents: list[str],
        *,
        convert_to_numpy: bool,
        normalize_embeddings: bool,
        show_progress_bar: bool,
    ) -> np.ndarray:
        assert convert_to_numpy
        assert normalize_embeddings
        assert not show_progress_bar
        embeddings = np.zeros((len(documents), 384), dtype=np.float32)
        for index in range(len(documents)):
            embeddings[index, index] = 1.0
        return embeddings


def test_build_and_verify_saves_vectors_and_original_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(main, "SentenceTransformer", FakeSentenceTransformer)
    documents = ["A sample about AI.", "A sample about Python."]

    result = main.build_and_verify(documents, tmp_path)

    assert result["embedding_shape"] == (2, 384)
    assert result["vector_count"] == 2
    assert result["index_path"].exists()
    assert result["documents_path"].exists()
    assert json.loads(result["documents_path"].read_text(encoding="utf-8")) == documents


def test_build_and_verify_rejects_empty_documents() -> None:
    with pytest.raises(ValueError, match="at least one non-empty document"):
        main.build_and_verify([])
