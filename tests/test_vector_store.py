"""Tests verifying text-to-vector embedding generation and FAISS storage."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sentence_transformers import SentenceTransformer

from vector_store import (
    DEFAULT_DOCUMENTS_PATH,
    DEFAULT_MODEL_NAME,
    FaissTextVectorStore,
    load_sample_documents,
)


@pytest.fixture(scope="module")
def embedding_model() -> SentenceTransformer:
    """Load the Hugging Face embedding model once for all tests in this module."""
    return SentenceTransformer(DEFAULT_MODEL_NAME)


def test_sample_documents_loaded() -> None:
    """Verify that sample documents exist and load with valid non-empty text."""
    docs = load_sample_documents(DEFAULT_DOCUMENTS_PATH)
    assert len(docs) >= 5
    for doc in docs:
        assert doc["id"]
        assert doc["title"]
        assert doc["text"]


def test_embeddings_stored_and_verified_in_faiss(
    tmp_path: Path,
    embedding_model: SentenceTransformer,
) -> None:
    """Verify embeddings are generated, stored in FAISS, persisted, and retrievable."""
    docs = load_sample_documents(DEFAULT_DOCUMENTS_PATH)
    store = FaissTextVectorStore(model_name=DEFAULT_MODEL_NAME, model=embedding_model)

    embeddings = store.add_documents(docs)
    assert embeddings.dtype == np.float32
    assert embeddings.shape == (len(docs), 384)
    assert store.index is not None
    assert store.index.ntotal == len(docs)

    index_path, metadata_path = store.save(tmp_path)
    assert index_path.exists()
    assert metadata_path.exists()

    reloaded = FaissTextVectorStore.load(tmp_path, model=embedding_model)
    summary = reloaded.verify_storage(expected_embeddings=embeddings)

    assert summary["vector_count"] == len(docs)
    assert summary["metadata_count"] == len(docs)
    assert summary["dimension"] == 384
    assert summary["all_vectors_finite"] is True
    assert summary["all_vectors_nonzero"] is True
    assert summary["embeddings_match_reconstructed"] is True
    assert summary["self_retrieval_passed"] is True


def test_semantic_search_returns_relevant_document(
    tmp_path: Path,
    embedding_model: SentenceTransformer,
) -> None:
    """Verify semantic queries retrieve the expected document and original text."""
    docs = load_sample_documents(DEFAULT_DOCUMENTS_PATH)
    store = FaissTextVectorStore(model_name=DEFAULT_MODEL_NAME, model=embedding_model)
    store.add_documents(docs)
    store.save(tmp_path)

    reloaded = FaissTextVectorStore.load(tmp_path, model=embedding_model)
    hits = reloaded.search("photovoltaic panels and utility battery storage", top_k=1)

    assert len(hits) == 1
    assert hits[0]["id"] == "doc-7"
    assert "solar" in hits[0]["text"].lower()
    assert 0.3 < hits[0]["score"] <= 1.01
