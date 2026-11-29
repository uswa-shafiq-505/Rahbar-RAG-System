"""A2 Proof 2: Modifying a document replaces its old chunks without leaving stale chunk_ids."""

from __future__ import annotations

import sys
import tempfile
import uuid
from pathlib import Path

from _common import (
    chroma_host_port,
    cleanup_collection,
    get_chroma_client,
    make_embed_fn,
    make_settings,
    write_proof_result,
)
from pipeline.run import run_pipeline

DOC_V1 = (
    "---\nsource: proof2_doc_2026-06.md\ntitle: Lab Policy\n"
    "doc_version: 2026-06\npages: 1\nsuperseded: false\n---\n"
    "# 1. Original Lab Section\n\n"
    "Students must log out of computing laboratory machines before leaving the room.\n"
)
DOC_V2 = (
    "---\nsource: proof2_doc_2026-06.md\ntitle: Lab Policy\n"
    "doc_version: 2026-06\npages: 1\nsuperseded: false\n---\n"
    "# 2. Revised Lab Section\n\n"
    "Students must save work to personal cloud storage and log out of laboratory terminals immediately.\n"
)


def main() -> int:
    host, port = chroma_host_port()
    col_name = f"a2_proof_2_{uuid.uuid4().hex[:8]}"
    client = get_chroma_client()
    embed_fn = make_embed_fn()
    source_name = "proof2_doc_2026-06.md"

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        corpus = work / "corpus"
        corpus.mkdir()
        doc_path = corpus / source_name
        doc_path.write_text(DOC_V1, encoding="utf-8")
        cfg = make_settings(work, col_name, corpus)

        try:
            run_pipeline(cfg, chroma_client=client, embed_fn=embed_fn)
            col = client.get_collection(col_name)
            before = col.get(where={"source": source_name})
            old_ids = sorted(before.get("ids") or [])

            doc_path.write_text(DOC_V2, encoding="utf-8")
            run_pipeline(cfg, chroma_client=client, embed_fn=embed_fn)
            after = col.get(where={"source": source_name})
            after_ids = sorted(after.get("ids") or [])
        finally:
            cleanup_collection(client, col_name)

    stale_ids = sorted(set(old_ids) & set(after_ids))
    new_ids = sorted(set(after_ids) - set(old_ids))
    passed = bool(old_ids) and bool(new_ids) and not stale_ids
    result = {
        "proof": "proof_2_changed_doc",
        "chroma": f"{host}:{port}",
        "collection": col_name,
        "source": source_name,
        "old_chunk_ids": old_ids,
        "after_chunk_ids": after_ids,
        "new_chunk_ids": new_ids,
        "stale_chunk_ids_remaining": stale_ids,
        "status": "PASS" if passed else "FAIL",
    }
    out_path = write_proof_result(2, result)
    print(
        f"{result['status']}: old_ids={len(old_ids)}, after_ids={len(after_ids)}, "
        f"new_ids={len(new_ids)}, stale_remaining={len(stale_ids)} ({out_path})"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
