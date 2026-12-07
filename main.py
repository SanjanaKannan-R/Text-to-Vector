"""CLI entry point for converting text documents to embeddings and storing them in FAISS."""

from __future__ import annotations

import argparse
from pathlib import Path

from vector_store import (
    DEFAULT_DOCUMENTS_PATH,
    DEFAULT_MODEL_NAME,
    DEFAULT_STORAGE_DIR,
    FaissTextVectorStore,
    load_sample_documents,
)

DEFAULT_DEMO_QUERIES = [
    "How do astronomers find planets around distant stars?",
    "Which library performs fast similarity search over dense vectors?",
    "What foods support cardiovascular health?",
]


def run_build_and_verify(
    documents_path: Path,
    storage_dir: Path,
    model_name: str,
    top_k: int,
) -> FaissTextVectorStore:
    """Build embeddings from sample documents, store them in FAISS, and verify persistence."""
    print(f"1. Loading sample documents from: {documents_path}")
    documents = load_sample_documents(documents_path)
    print(f"   Loaded {len(documents)} documents:")
    for doc in documents:
        print(f"   - [{doc['id']}] {doc['title']}")

    print(f"\n2. Loading Hugging Face embedding model: {model_name}")
    store = FaissTextVectorStore(model_name=model_name)

    print("\n3. Converting text documents into numerical vectors and storing in FAISS...")
    embeddings = store.add_documents(documents)
    preview = ", ".join(f"{value:.4f}" for value in embeddings[0][:6])
    print(f"   Generated embeddings shape: {embeddings.shape}, dtype: {embeddings.dtype}")
    print(f"   Sample vector preview (doc-1, first 6 dims): [{preview}, ...]")

    index_path, metadata_path = store.save(storage_dir)
    print(f"\n4. Saved FAISS index to: {index_path}")
    print(f"   Saved original text metadata to: {metadata_path}")

    print("\n5. Reloading FAISS index from disk and verifying stored vectors...")
    reloaded_store = FaissTextVectorStore.load(storage_dir, model=store.model)
    summary = reloaded_store.verify_storage(expected_embeddings=embeddings)
    print("   Verification passed:")
    print(f"   - Stored vectors in FAISS (ntotal): {summary['vector_count']}")
    print(f"   - Paired text records: {summary['metadata_count']}")
    print(f"   - Vector dimension: {summary['dimension']}")
    print(f"   - Reconstructed vectors match generated embeddings: {summary['embeddings_match_reconstructed']}")
    print(f"   - Max reconstruction error: {summary['max_reconstruction_diff']:.2e}")
    print(f"   - Exact-text self-retrieval passed: {summary['self_retrieval_passed']}")

    print("\n6. Sample semantic similarity queries against stored FAISS vectors:")
    for query in DEFAULT_DEMO_QUERIES:
        print(f"\n   Query: \"{query}\"")
        for rank, hit in enumerate(reloaded_store.search(query, top_k=top_k), start=1):
            print(
                f"   #{rank} [score={hit['score']:.4f}, faiss_id={hit['faiss_id']}, id={hit['id']}] "
                f"{hit['title']}: {hit['text']}"
            )
    return reloaded_store


def run_single_query(
    query: str,
    documents_path: Path,
    storage_dir: Path,
    model_name: str,
    top_k: int,
    rebuild: bool,
) -> None:
    """Query an existing FAISS store, building it first if missing or requested."""
    if rebuild or not (storage_dir / "faiss_index.bin").exists():
        store = run_build_and_verify(documents_path, storage_dir, model_name, top_k)
    else:
        store = FaissTextVectorStore.load(storage_dir)

    print(f"\nSearch results for query: \"{query}\"")
    for rank, hit in enumerate(store.search(query, top_k=top_k), start=1):
        print(
            f"#{rank} [score={hit['score']:.4f}, faiss_id={hit['faiss_id']}, id={hit['id']}] "
            f"{hit['title']}: {hit['text']}"
        )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for building, verifying, or querying the FAISS vector store."""
    parser = argparse.ArgumentParser(
        description="Convert text documents into all-MiniLM-L6-v2 embeddings and store them in FAISS."
    )
    parser.add_argument(
        "--documents",
        type=Path,
        default=DEFAULT_DOCUMENTS_PATH,
        help="Path to the JSON file containing sample documents.",
    )
    parser.add_argument(
        "--storage-dir",
        type=Path,
        default=DEFAULT_STORAGE_DIR,
        help="Directory where the FAISS index and text metadata are stored.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL_NAME,
        help="Hugging Face sentence-transformers model identifier.",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Optional text query to search against the stored FAISS vectors.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=2,
        help="Number of top similar documents to display per query.",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild the FAISS index from the sample documents before querying.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the text-to-vector build, storage, verification, and optional query flow."""
    args = parse_args()
    if args.query:
        run_single_query(
            query=args.query,
            documents_path=args.documents,
            storage_dir=args.storage_dir,
            model_name=args.model,
            top_k=args.top_k,
            rebuild=args.rebuild,
        )
    else:
        run_build_and_verify(
            documents_path=args.documents,
            storage_dir=args.storage_dir,
            model_name=args.model,
            top_k=args.top_k,
        )


if __name__ == "__main__":
    main()
