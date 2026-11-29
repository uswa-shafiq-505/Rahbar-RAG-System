"""A2 Proof 3: Deleting a document removes its chunks cleanly with zero orphan chunk_ids."""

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

KEEP_DOC = (
    "---\nsource: proof3_keep_2026-06.md\ntitle: Library Policy\n"
    "doc_version: 2026-06\npages: 1\nsuperseded: false\n---\n"
    "# Library Policy\n\n1.1 Students may borrow up to five library books for fourteen days.\n"
)
DROP_DOC = (
    "---\nsource: proof3_drop_2026-06.md\ntitle: Hostel Policy\n"
    "doc_version: 2026-06\npages: 1\nsuperseded: false\n---\n"
    "# Hostel Policy\n\n1.1 Students may keep one small personal laptop in their hostel room for the whole semester.\n"
)


def main() -> int:
    host, port = chroma_host_port()
    col_name = f"a2_proof_3_{uuid.uuid4().hex[:8]}"
    client = get_chroma_client()
    embed_fn = make_embed_fn()

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        corpus = work / "corpus"
        corpus.mkdir()
        (corpus / "proof3_keep_2026-06.md").write_text(KEEP_DOC, encoding="utf-8")
        drop_path = corpus / "proof3_drop_2026-06.md"
        drop_path.write_text(DROP_DOC, encoding="utf-8")
        cfg = make_settings(work, col_name, corpus)

        try:
            run_pipeline(cfg, chroma_client=client, embed_fn=embed_fn)
            col = client.get_collection(col_name)
            count_before = col.count()
            drop_before_ids = list(col.get(where={"source": "proof3_drop_2026-06.md"}).get("ids") or [])

            drop_path.unlink()
            run_pipeline(cfg, chroma_client=client, embed_fn=embed_fn)
            count_after = col.count()
            orphan_ids = list(col.get(where={"source": "proof3_drop_2026-06.md"}).get("ids") or [])
        finally:
            cleanup_collection(client, col_name)

    expected_after = count_before - len(drop_before_ids)
    passed = bool(drop_before_ids) and count_after == expected_after and len(orphan_ids) == 0
    result = {
        "proof": "proof_3_deleted_doc",
        "chroma": f"{host}:{port}",
        "collection": col_name,
        "count_before": count_before,
        "deleted_doc_chunk_count": len(drop_before_ids),
        "expected_count_after": expected_after,
        "count_after": count_after,
        "orphan_chunk_ids": orphan_ids,
        "status": "PASS" if passed else "FAIL",
    }
    out_path = write_proof_result(3, result)
    print(
        f"{result['status']}: count {count_before} -> {count_after} "
        f"(expected {expected_after}), orphans={len(orphan_ids)} ({out_path})"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
