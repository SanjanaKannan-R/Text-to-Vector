"""Convert sample text to embeddings, save them in FAISS, and verify storage."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypedDict

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DOCUMENTS = [
    "Artificial intelligence enables machines to perform intelligent tasks.",
    "Machine learning is a branch of artificial intelligence.",
    "Cyber security protects computer systems from digital attacks.",
    "Python is a popular programming language.",
    "Deep learning uses neural networks to learn from data.",
]
OUTPUT_DIR = Path(__file__).resolve().parent
INDEX_PATH = OUTPUT_DIR / "faiss_index.bin"
DOCUMENTS_PATH = OUTPUT_DIR / "documents.json"


class BuildResult(TypedDict):
    """Summary of generated and verified vector storage."""

    embedding_shape: tuple[int, ...]
    vector_count: int
    index_path: Path
    documents_path: Path
    documents: list[str]


def build_and_verify(
    documents: list[str] = DOCUMENTS,
    output_dir: Path = OUTPUT_DIR,
) -> BuildResult:
    """Embed the documents, save them, reload them, and verify the saved data."""
    if not documents or any(not text.strip() for text in documents):
        raise ValueError("Provide at least one non-empty document.")

    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode(
        documents,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    output_dir.mkdir(parents=True, exist_ok=True)
    index_path = output_dir / "faiss_index.bin"
    documents_path = output_dir / "documents.json"
    faiss.write_index(index, str(index_path))
    documents_path.write_text(json.dumps(documents, indent=2), encoding="utf-8")

    saved_index = faiss.read_index(str(index_path))
    saved_documents = json.loads(documents_path.read_text(encoding="utf-8"))
    saved_embeddings = np.vstack(
        [saved_index.reconstruct(vector_id) for vector_id in range(saved_index.ntotal)]
    )

    if saved_index.ntotal != len(documents) or saved_documents != documents:
        raise RuntimeError("Stored vectors and documents do not match the input.")
    if not np.allclose(saved_embeddings, embeddings):
        raise RuntimeError("Stored FAISS vectors do not match the generated embeddings.")

    return {
        "embedding_shape": embeddings.shape,
        "vector_count": int(saved_index.ntotal),
        "index_path": index_path,
        "documents_path": documents_path,
        "documents": saved_documents,
    }


def main() -> None:
    """Run the text-to-vector storage example."""
    result = build_and_verify()
    print(f"Embedding shape: {result['embedding_shape']}")
    print(f"Vectors stored: {result['vector_count']}")
    print(f"FAISS index saved to: {result['index_path']}")
    print(f"Original documents saved to: {result['documents_path']}")
    print("\nVerification results")
    for vector_id, document in enumerate(result["documents"]):
        print(f"\nVector ID: {vector_id}")
        print(f"Original text: {document}")
    print("\nStorage verification successful!")


if __name__ == "__main__":
    main()
