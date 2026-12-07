"""Utilities for generating text embeddings and storing them in FAISS."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_DOCUMENTS_PATH = Path("data/sample_documents.json")
DEFAULT_STORAGE_DIR = Path("storage")
INDEX_FILENAME = "faiss_index.bin"
METADATA_FILENAME = "documents_metadata.json"


def load_sample_documents(path: Path = DEFAULT_DOCUMENTS_PATH) -> list[dict[str, str]]:
    """Load sample documents from a JSON file and validate required text fields."""
    if not path.exists():
        raise FileNotFoundError(f"Sample documents file not found: {path}")

    raw_data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw_data, list) or not raw_data:
        raise ValueError("Sample documents JSON must contain a non-empty list.")

    documents: list[dict[str, str]] = []
    for idx, item in enumerate(raw_data):
        if not isinstance(item, dict) or not str(item.get("text", "")).strip():
            raise ValueError(f"Document at index {idx} must be an object with non-empty 'text'.")
        documents.append(
            {
                "id": str(item.get("id") or f"doc-{idx + 1}"),
                "title": str(item.get("title") or f"Document {idx + 1}"),
                "text": str(item["text"]).strip(),
            }
        )
    return documents


class FaissTextVectorStore:
    """Stores sentence-transformer embeddings in FAISS alongside original text metadata."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        model: SentenceTransformer | None = None,
    ) -> None:
        self.model_name = model_name
        self.model = model if model is not None else SentenceTransformer(model_name)
        dimension = self.model.get_sentence_embedding_dimension()
        if dimension is None:
            raise ValueError(f"Could not determine embedding dimension for model '{model_name}'.")
        self.dimension = int(dimension)
        self.index: faiss.IndexFlatIP | None = None
        self.documents: list[dict[str, str | int]] = []

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        """Encode texts into L2-normalized float32 embeddings compatible with FAISS."""
        if not texts:
            raise ValueError("Cannot encode an empty list of texts.")
        cleaned = [text.strip() for text in texts]
        if any(not text for text in cleaned):
            raise ValueError("All texts to encode must be non-empty.")

        embeddings = self.model.encode(
            cleaned,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.ascontiguousarray(embeddings, dtype=np.float32)

    def add_documents(self, documents: list[dict[str, str]]) -> np.ndarray:
        """Convert document texts to vectors and store them with original text in FAISS."""
        if not documents:
            raise ValueError("Cannot add an empty list of documents.")

        texts = [str(doc["text"]).strip() for doc in documents]
        embeddings = self.encode_texts(texts)

        if self.index is None:
            # IndexFlatIP over L2-normalized vectors computes exact cosine similarity
            # and supports reconstruct() for stored-vector verification.
            self.index = faiss.IndexFlatIP(self.dimension)
        elif embeddings.shape[1] != self.index.d:
            raise ValueError(
                f"Embedding dimension {embeddings.shape[1]} does not match index dimension {self.index.d}."
            )

        start_id = self.index.ntotal
        self.index.add(embeddings)

        for offset, doc in enumerate(documents):
            self.documents.append(
                {
                    "faiss_id": start_id + offset,
                    "id": str(doc.get("id") or f"doc-{start_id + offset + 1}"),
                    "title": str(doc.get("title") or f"Document {start_id + offset + 1}"),
                    "text": texts[offset],
                }
            )
        return embeddings

    def save(self, storage_dir: Path = DEFAULT_STORAGE_DIR) -> tuple[Path, Path]:
        """Persist the FAISS index binary and paired text metadata to disk."""
        if self.index is None or self.index.ntotal == 0:
            raise ValueError("Cannot save an empty FAISS vector store.")
        if self.index.ntotal != len(self.documents):
            raise RuntimeError("FAISS vector count does not match stored document metadata count.")

        storage_dir.mkdir(parents=True, exist_ok=True)
        index_path = storage_dir / INDEX_FILENAME
        metadata_path = storage_dir / METADATA_FILENAME

        faiss.write_index(self.index, str(index_path))
        payload = {
            "model_name": self.model_name,
            "dimension": self.dimension,
            "vector_count": int(self.index.ntotal),
            "documents": self.documents,
        }
        metadata_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return index_path, metadata_path

    @classmethod
    def load(
        cls,
        storage_dir: Path = DEFAULT_STORAGE_DIR,
        model: SentenceTransformer | None = None,
    ) -> "FaissTextVectorStore":
        """Load a persisted FAISS index and its paired original text metadata."""
        index_path = storage_dir / INDEX_FILENAME
        metadata_path = storage_dir / METADATA_FILENAME
        if not index_path.exists():
            raise FileNotFoundError(f"FAISS index file not found: {index_path}")
        if not metadata_path.exists():
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        index = faiss.read_index(str(index_path))
        documents = metadata.get("documents", [])

        if index.ntotal != len(documents):
            raise RuntimeError(
                f"Persisted FAISS count ({index.ntotal}) does not match metadata count ({len(documents)})."
            )

        store = cls(model_name=metadata["model_name"], model=model)
        if index.d != store.dimension:
            raise RuntimeError(
                f"Persisted FAISS dimension ({index.d}) does not match model dimension ({store.dimension})."
            )
        store.index = index
        store.documents = documents
        return store

    def get_stored_vector(self, faiss_id: int) -> np.ndarray:
        """Reconstruct a single stored vector directly from the FAISS index."""
        if self.index is None or self.index.ntotal == 0:
            raise ValueError("FAISS index is empty.")
        if faiss_id < 0 or faiss_id >= self.index.ntotal:
            raise IndexError(f"FAISS id {faiss_id} is out of bounds for size {self.index.ntotal}.")
        return np.asarray(self.index.reconstruct(faiss_id), dtype=np.float32)

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Encode a query string and return the top-k matching documents from FAISS."""
        if self.index is None or self.index.ntotal == 0:
            raise ValueError("FAISS index is empty.")
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        query_vector = self.encode_texts([query])
        limit = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(query_vector, limit)

        results: list[dict[str, Any]] = []
        for score, faiss_id in zip(scores[0], indices[0]):
            if faiss_id == -1:
                continue
            doc = self.documents[int(faiss_id)]
            results.append(
                {
                    "faiss_id": int(faiss_id),
                    "id": doc["id"],
                    "title": doc["title"],
                    "text": doc["text"],
                    "score": float(score),
                }
            )
        return results

    def verify_storage(
        self,
        expected_embeddings: np.ndarray | None = None,
        atol: float = 1e-5,
    ) -> dict[str, Any]:
        """Verify FAISS count, dimension, reconstructed vectors, and self-retrieval integrity."""
        if self.index is None or self.index.ntotal == 0:
            raise AssertionError("Verification failed: FAISS index has no stored vectors.")

        vector_count = int(self.index.ntotal)
        metadata_count = len(self.documents)
        if vector_count != metadata_count:
            raise AssertionError(
                f"Verification failed: FAISS count ({vector_count}) != metadata count ({metadata_count})."
            )
        if self.index.d != self.dimension:
            raise AssertionError(
                f"Verification failed: FAISS dimension ({self.index.d}) != expected ({self.dimension})."
            )

        reconstructed = np.vstack([self.get_stored_vector(i) for i in range(vector_count)])
        all_vectors_finite = bool(np.isfinite(reconstructed).all())
        norms = np.linalg.norm(reconstructed, axis=1)
        all_vectors_nonzero = bool(np.all(norms > 0.0))

        if not all_vectors_finite or not all_vectors_nonzero:
            raise AssertionError("Verification failed: stored vectors contain invalid or zero values.")

        max_diff: float | None = None
        embeddings_match: bool | None = None
        if expected_embeddings is not None:
            expected_f32 = np.asarray(expected_embeddings, dtype=np.float32)
            if reconstructed.shape != expected_f32.shape:
                raise AssertionError(
                    f"Shape mismatch: reconstructed {reconstructed.shape} vs expected {expected_f32.shape}."
                )
            max_diff = float(np.max(np.abs(reconstructed - expected_f32)))
            embeddings_match = bool(np.allclose(reconstructed, expected_f32, atol=atol))
            if not embeddings_match:
                raise AssertionError(
                    f"Verification failed: reconstructed FAISS vectors differ by up to {max_diff}."
                )

        self_retrieval_passed = True
        for doc in self.documents:
            top_hit = self.search(str(doc["text"]), top_k=1)[0]
            if top_hit["faiss_id"] != doc["faiss_id"] or top_hit["score"] < 0.99:
                self_retrieval_passed = False
                raise AssertionError(
                    f"Self-retrieval failed for doc '{doc['id']}': got '{top_hit['id']}' ({top_hit['score']:.4f})."
                )

        return {
            "vector_count": vector_count,
            "metadata_count": metadata_count,
            "dimension": int(self.index.d),
            "all_vectors_finite": all_vectors_finite,
            "all_vectors_nonzero": all_vectors_nonzero,
            "embeddings_match_reconstructed": embeddings_match,
            "max_reconstruction_diff": max_diff,
            "self_retrieval_passed": self_retrieval_passed,
        }
