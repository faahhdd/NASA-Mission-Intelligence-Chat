import os
import chromadb
from chromadb.config import Settings
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from typing import Dict, List, Optional
from pathlib import Path


def discover_chroma_backends() -> Dict[str, Dict[str, str]]:
    """Discover available ChromaDB backends in the project directory"""
    backends: Dict[str, Dict[str, str]] = {}
    current_dir = Path(".")

    # Look for ChromaDB directories that follow the conventional naming pattern.
    chroma_dirs = [
        d for d in current_dir.iterdir()
        if d.is_dir() and (d.name.startswith("chroma_db") or d.name.startswith("chroma-db"))
    ]

    for chroma_dir in chroma_dirs:
        try:
            client = chromadb.PersistentClient(
                path=str(chroma_dir),
                settings=Settings(anonymized_telemetry=False),
            )

            collections = client.list_collections()

            for collection in collections:
                # In chromadb >=0.5 list_collections returns Collection objects with a .name attribute.
                collection_name = getattr(collection, "name", str(collection))

                key = f"{chroma_dir.name}::{collection_name}"

                try:
                    coll = client.get_collection(collection_name)
                    doc_count = coll.count()
                except Exception:
                    doc_count = "unknown"

                backends[key] = {
                    "directory": str(chroma_dir),
                    "collection_name": collection_name,
                    "display_name": f"{chroma_dir.name} / {collection_name} ({doc_count} docs)",
                    "document_count": str(doc_count),
                }

        except Exception as e:
            err_short = str(e)[:80]
            backends[f"{chroma_dir.name}::error"] = {
                "directory": str(chroma_dir),
                "collection_name": "",
                "display_name": f"{chroma_dir.name} (error: {err_short})",
                "document_count": "0",
            }

    return backends


def initialize_rag_system(chroma_dir: str, collection_name: str):
    """Initialize the RAG system with specified backend"""
    client = chromadb.PersistentClient(
        path=chroma_dir,
        settings=Settings(anonymized_telemetry=False),
    )

    # Attach the same OpenAI embedding function used at ingest so
    # query_texts get embedded with the matching model.
    api_key = os.getenv("CHROMA_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")
    embedding_function = None
    if api_key:
        base_url = os.getenv("OPENAI_BASE_URL")
        if base_url:
            embedding_function = OpenAIEmbeddingFunction(
                api_key=api_key,
                model_name="text-embedding-3-small",
                api_base=base_url,
            )
        else:
            embedding_function = OpenAIEmbeddingFunction(
                api_key=api_key,
                model_name="text-embedding-3-small",
            )

    if embedding_function is not None:
        collection = client.get_collection(collection_name, embedding_function=embedding_function)
    else:
        collection = client.get_collection(collection_name)

    return collection, True, None


def retrieve_documents(collection, query: str, n_results: int = 3,
                       mission_filter: Optional[str] = None) -> Optional[Dict]:
    """Retrieve relevant documents from ChromaDB with optional filtering"""

    where_filter = None
    if mission_filter and mission_filter.lower() not in ("all", "none", ""):
        where_filter = {"mission": mission_filter}

    results = collection.query(
        query_texts=[query],
        n_results=n_results,
        where=where_filter,
    )

    return results


def format_context(documents: List[str], metadatas: List[Dict]) -> str:
    """Format retrieved documents into context"""
    if not documents:
        return ""

    context_parts: List[str] = ["=== RETRIEVED NASA MISSION DOCUMENTS ==="]

    seen = set()
    for idx, (doc, meta) in enumerate(zip(documents, metadatas), start=1):
        # Skip duplicates that may appear from chunk overlap.
        snippet_key = doc[:120]
        if snippet_key in seen:
            continue
        seen.add(snippet_key)

        meta = meta or {}
        mission = str(meta.get("mission", "unknown")).replace("_", " ").title()
        source = meta.get("source", "unknown_source")
        category = str(meta.get("document_category", "general")).replace("_", " ").title()

        header = f"\n[Source {idx}] Mission: {mission} | Document: {source} | Category: {category}"
        context_parts.append(header)

        # Truncate very long chunks to keep prompt size manageable.
        max_chars = 1500
        if len(doc) > max_chars:
            context_parts.append(doc[:max_chars] + " ...[truncated]")
        else:
            context_parts.append(doc)

    return "\n".join(context_parts)
