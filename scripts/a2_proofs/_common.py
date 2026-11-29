"""Shared helpers for Assignment 03 Part A2 incremental-update proof scripts."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for _sub in (REPO_ROOT / "indexer", REPO_ROOT / "api", REPO_ROOT):
    _s = str(_sub)
    if _s not in sys.path:
        sys.path.insert(0, _s)

from pipeline.config import IndexerSettings  # noqa: E402
from pipeline.embed import embed as real_embed  # noqa: E402
from pipeline.models import Chunk  # noqa: E402


def chroma_host_port() -> tuple[str, int]:
    return (
        os.environ.get("CHROMA_HOST", "localhost"),
        int(os.environ.get("CHROMA_PORT", "8000")),
    )


def get_chroma_client() -> Any:
    import chromadb

    host, port = chroma_host_port()
    return chromadb.HttpClient(host=host, port=port)


def make_settings(
    work_dir: Path,
    collection: str,
    corpus_dir: Path | None = None,
) -> IndexerSettings:
    host, port = chroma_host_port()
    return IndexerSettings(
        embed_model=os.environ.get("EMBED_MODEL", "nomic-embed-text"),
        chroma_host=host,
        chroma_port=port,
        collection=collection,
        corpus_dir=str(corpus_dir or (work_dir / "corpus")),
        chunk_size=int(os.environ.get("CHUNK_SIZE", "400")),
        chunk_overlap=int(os.environ.get("CHUNK_OVERLAP", "50")),
        ollama_url=os.environ.get("OLLAMA_URL", "http://localhost:11434"),
        verify_enabled=True,
        verify_near_dup_threshold=0.95,
        quarantine_dir=str(work_dir / "quarantine"),
        lake_dir=str(work_dir / "lake"),
        verify_report_path=str(work_dir / "verify_reports"),
    )


def stub_embed_chunk(text: str, dim: int = 384) -> list[float]:
    vec = [0.0] * dim
    for tok in text.lower().split():
        h = int.from_bytes(hashlib.sha256(tok.encode("utf-8")).digest()[:4], "big")
        vec[h % dim] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def make_embed_fn() -> Any:
    if os.environ.get("USE_STUB_EMBED", "").lower() in {"1", "true", "yes"}:
        def _stub(chunks: list[Chunk], _cfg: IndexerSettings) -> list[list[float]]:
            return [stub_embed_chunk(c.text) for c in chunks]
        return _stub

    def _real(chunks: list[Chunk], cfg: IndexerSettings) -> list[list[float]]:
        return real_embed(chunks, cfg)  # type: ignore[arg-type]

    return _real


def write_proof_result(proof_num: int, payload: dict[str, Any]) -> Path:
    out_dir = REPO_ROOT / "eval" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = out_dir / f"a2_proof_{proof_num}_{ts}.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out_path


def cleanup_collection(client: Any, name: str) -> None:
    try:
        client.delete_collection(name=name)
    except Exception:  # noqa: BLE001
        pass
