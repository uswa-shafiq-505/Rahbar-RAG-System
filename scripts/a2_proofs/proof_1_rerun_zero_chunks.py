"""A2 Proof 1: Re-running unchanged corpus embeds 0 new chunks."""

from __future__ import annotations

import json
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

DOC1 = (
    "---\nsource: proof1_rules_2026-06.md\ntitle: Attendance Policy\n"
    "doc_version: 2026-06\npages: 1\nsuperseded: false\n---\n"
    "# Attendance Policy\n\n1.1 Students must maintain at least 80 percent attendance "
    "in lectures, laboratories, tutorials, and seminars throughout the semester.\n"
)
DOC2 = (
    "---\nsource: proof1_fees_2026-06.md\ntitle: Tuition Fee Schedule\n"
    "doc_version: 2026-06\npages: 1\nsuperseded: false\n---\n"
    "# Tuition Fee Schedule\n\n2.1 Undergraduate tuition fee is 12,000 rupees per credit hour "
    "with a one-time admission fee of 30,000 rupees and refundable security deposit.\n"
)


def main() -> int:
    host, port = chroma_host_port()
    col_name = f"a2_proof_1_{uuid.uuid4().hex[:8]}"
    client = get_chroma_client()
    embed_fn = make_embed_fn()

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        corpus = work / "corpus"
        corpus.mkdir()
        (corpus / "proof1_rules_2026-06.md").write_text(DOC1, encoding="utf-8")
        (corpus / "proof1_fees_2026-06.md").write_text(DOC2, encoding="utf-8")
        cfg = make_settings(work, col_name, corpus)

        try:
            chunks_run1 = run_pipeline(cfg, chroma_client=client, embed_fn=embed_fn)
            count_after_run1 = client.get_collection(col_name).count()

            chunks_run2 = run_pipeline(cfg, chroma_client=client, embed_fn=embed_fn)
            count_after_run2 = client.get_collection(col_name).count()

            reports = sorted(Path(cfg.verify_report_path).glob("verify-*.jsonl"))
            last_report_rows = (
                [json.loads(line) for line in reports[-1].read_text(encoding="utf-8").splitlines() if line.strip()]
                if reports
                else []
            )
            all_skipped = bool(last_report_rows) and all(r.get("skipped") is True for r in last_report_rows)
        finally:
            cleanup_collection(client, col_name)

    passed = chunks_run1 > 0 and chunks_run2 == 0 and count_after_run1 == count_after_run2 and all_skipped
    result = {
        "proof": "proof_1_rerun_zero_chunks",
        "chroma": f"{host}:{port}",
        "collection": col_name,
        "chunks_stored_run1": chunks_run1,
        "chunks_stored_run2": chunks_run2,
        "chroma_count_run1": count_after_run1,
        "chroma_count_run2": count_after_run2,
        "all_docs_skipped_run2": all_skipped,
        "status": "PASS" if passed else "FAIL",
    }
    out_path = write_proof_result(1, result)
    print(
        f"{result['status']}: run1_chunks={chunks_run1}, run2_chunks={chunks_run2}, "
        f"chroma_count {count_after_run1} -> {count_after_run2}, skipped={all_skipped} ({out_path})"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
