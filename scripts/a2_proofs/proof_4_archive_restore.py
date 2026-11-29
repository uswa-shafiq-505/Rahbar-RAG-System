"""A2 Proof 4: Archiving (superseded=True) excludes chunks from default retrieval and restoring re-enables them."""

from __future__ import annotations

import os
import sys
import uuid

from _common import (
    chroma_host_port,
    cleanup_collection,
    get_chroma_client,
    write_proof_result,
)
from app.config import Settings
from app.retrieval.chroma import ChromaRetriever
from app.services.embedding import embed_query


def main() -> int:
    host, port = chroma_host_port()
    ollama_url = os.environ.get("OLLAMA_URL", "http://localhost:11434")
    embed_model = os.environ.get("EMBED_MODEL", "nomic-embed-text")
    col_name = f"a2_proof_4_{uuid.uuid4().hex[:8]}"
    chunk_id = "proof4-doc-0"
    client = get_chroma_client()

    settings = Settings(
        retriever="chroma",
        chroma_host=host,
        chroma_port=port,
        collection=col_name,
        embed_model=embed_model,
        ollama_url=ollama_url,
    )
    doc_text = "Students must maintain 80 percent minimum attendance across lectures and labs."
    vec = embed_query(doc_text, settings)
    base_meta = {
        "source": "proof4_rules_2023.md",
        "section": "1. Attendance",
        "page": 1,
        "doc_version": "2023-08",
        "superseded": False,
    }

    try:
        col = client.get_or_create_collection(
            name=col_name,
            metadata={"embed_model": embed_model, "embed_dim": len(vec), "index_version": "v1"},
        )
        col.upsert(ids=[chunk_id], documents=[doc_text], embeddings=[vec], metadatas=[base_meta])
        retriever = ChromaRetriever(settings)

        query = "What is the minimum attendance rule?"
        hits_active = [p.chunk_id for p in retriever.retrieve(query, k=5)]

        col.update(ids=[chunk_id], metadatas=[{**base_meta, "superseded": True}])
        hits_archived = [p.chunk_id for p in retriever.retrieve(query, k=5)]

        col.update(ids=[chunk_id], metadatas=[{**base_meta, "superseded": False}])
        hits_restored = [p.chunk_id for p in retriever.retrieve(query, k=5)]
    finally:
        cleanup_collection(client, col_name)

    passed = (
        chunk_id in hits_active
        and chunk_id not in hits_archived
        and chunk_id in hits_restored
    )
    result = {
        "proof": "proof_4_archive_restore",
        "chroma": f"{host}:{port}",
        "collection": col_name,
        "chunk_id": chunk_id,
        "hits_active": hits_active,
        "hits_archived": hits_archived,
        "hits_restored": hits_restored,
        "status": "PASS" if passed else "FAIL",
    }
    out_path = write_proof_result(4, result)
    print(
        f"{result['status']}: active={chunk_id in hits_active}, "
        f"excluded_when_superseded={chunk_id not in hits_archived}, "
        f"restored={chunk_id in hits_restored} ({out_path})"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
