"""The indexer Job's entry point. It runs once and exits (section 4.2).

    python -m pipeline.run --dummy    # week 1: three fake chunks, no model needed
    python -m pipeline.run            # the real pipeline: extract, verify, clean, chunk, embed, store

Exit code 0 means the index was written; anything else fails the Job, and
Kubernetes retries it up to the Job's backoffLimit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .config import IndexerSettings, get_settings
from .models import Chunk, Document
from .verify import DocumentMeta, derive_doc_id, verify_document


def log(msg: str, **fields: object) -> None:
    print(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                      "logger": "rahbar.indexer", "msg": msg, **fields}), flush=True)


def _utc_now_iso() -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")


def _doc_meta(doc: Document, doc_id: str | None = None) -> DocumentMeta:
    full_text = "\n".join(p.text for p in doc.pages)
    content_hash = doc.content_hash or hashlib.sha256(full_text.encode("utf-8")).hexdigest()
    resolved_id = doc_id or derive_doc_id(doc.source, doc.title)
    return DocumentMeta(
        doc_id=resolved_id,
        content_hash=content_hash,
        doc_version=doc.doc_version,
        title=doc.title,
        source=doc.source,
    )


def load_existing_meta(chroma_client: Any, collection_name: str) -> dict[str, DocumentMeta]:
    """Load previously indexed document metadata ONLY from Chroma; return {} if empty/absent."""
    if chroma_client is None:
        return {}
    try:
        collection = chroma_client.get_collection(name=collection_name)
    except Exception:  # noqa: BLE001
        return {}
    try:
        try:
            result = collection.get(include=["metadatas", "embeddings"])
        except Exception:  # noqa: BLE001
            result = collection.get(include=["metadatas"])
    except Exception:  # noqa: BLE001
        return {}
    metadatas = (result or {}).get("metadatas") or []
    embeddings = (result or {}).get("embeddings")
    embeddings = [] if embeddings is None else embeddings
    existing: dict[str, DocumentMeta] = {}
    for idx, meta in enumerate(metadatas):
        if not isinstance(meta, dict):
            continue
        source = str(meta.get("source") or "")
        title = str(meta["title"]) if meta.get("title") is not None else None
        doc_id = derive_doc_id(source) if source else ""
        if not doc_id:
            continue
        content_hash = str(meta.get("content_hash") or "")
        doc_version = str(meta["doc_version"]) if meta.get("doc_version") else None
        raw_emb = embeddings[idx] if idx < len(embeddings) else None
        emb = [float(x) for x in raw_emb] if raw_emb is not None else None
        prev_emb = existing[doc_id].embedding if doc_id in existing else None
        existing[doc_id] = DocumentMeta(
            doc_id=doc_id,
            content_hash=content_hash,
            doc_version=doc_version,
            title=title,
            source=source or None,
            embedding=prev_emb or emb,
            in_chroma=True,
        )
    return existing


def _front_matter(path: Path) -> dict[str, str]:
    """Read `key: value` lines between leading '---' markers (used by eval/fixtures)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0].strip() != "---":
        return {}
    meta: dict[str, str] = {}
    for line in lines[1:]:
        if line.strip() == "---":
            break
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    return meta


def discover(corpus_dir: str) -> list[tuple[Path, str, bool]]:
    """List (path, doc_version, superseded) for every document to index.

    corpus/fetch.py writes _index.json next to the files it downloads; use it when
    present. Otherwise read Markdown front matter (the CI fixtures work this way).
    """
    root = Path(corpus_dir)
    index = root / "_index.json"
    if index.exists():
        entries = json.loads(index.read_text(encoding="utf-8"))
        return [(root / e["file"], str(e.get("doc_version", "unknown")),
                 bool(e.get("superseded", False))) for e in entries]
    found = []
    for path in sorted(root.glob("*")):
        if path.suffix.lower() not in {".pdf", ".md", ".html", ".txt"}:
            continue
        if path.name.lower().startswith("readme"):
            continue
        meta = _front_matter(path) if path.suffix.lower() == ".md" else {}
        found.append((path, meta.get("doc_version", "unknown"),
                      meta.get("superseded", "false").lower() == "true"))
    return found


def run_pipeline(
    settings: IndexerSettings,
    *,
    chroma_client: Any | None = None,
    extract_fn: Callable[[str, str, bool], Document] | None = None,
    embed_fn: Callable[[list[Chunk], IndexerSettings], list[list[float]]] | None = None,
    store_fn: Callable[[list[Chunk], list[list[float]], IndexerSettings], int] | None = None,
) -> int:
    from .chunk import chunk
    from .clean import clean
    from .embed import embed
    from .extract import extract
    from .store import get_client, store

    def _default_embed(chunks: list[Chunk], cfg: IndexerSettings) -> list[list[float]]:
        return embed(chunks, cfg)  # type: ignore[arg-type]

    def _default_store(
        chunks: list[Chunk], vecs: list[list[float]], cfg: IndexerSettings
    ) -> int:
        return store(chunks, vecs, cfg)  # type: ignore[arg-type]

    active_extract = extract_fn or extract
    active_embed = embed_fn or _default_embed
    active_store = store_fn or _default_store

    documents = discover(settings.corpus_dir)
    if not documents:
        raise SystemExit(f"no documents found in {settings.corpus_dir}")

    def _order_key(item: Any) -> tuple[int, str]:
        # a file whose front matter names another source is a copy: process originals first
        p = item[0]
        declared = ""
        if p.suffix.lower() in {".md", ".txt"}:
            try:
                declared = _front_matter(p).get("source", "")
            except Exception:  # noqa: BLE001
                declared = ""
        return (0 if declared in ("", p.name) else 1, p.name)

    documents = sorted(documents, key=_order_key)

    if not settings.verify_enabled:
        all_chunks: list[Chunk] = []
        for path, doc_version, superseded in documents:
            doc = clean(active_extract(str(path), doc_version, superseded))
            pieces = chunk(doc, settings.chunk_size, settings.chunk_overlap)
            log("chunked", source=path.name, chunks=len(pieces))
            all_chunks.extend(pieces)
        vectors = active_embed(all_chunks, settings)
        return active_store(all_chunks, vectors, settings)

    if chroma_client is None:
        try:
            chroma_client = get_client(settings)
        except Exception:  # noqa: BLE001
            chroma_client = None

    existing_meta = load_existing_meta(chroma_client, settings.collection)
    Path(settings.lake_dir).mkdir(parents=True, exist_ok=True)
    Path(settings.quarantine_dir).mkdir(parents=True, exist_ok=True)
    report_path = Path(settings.verify_report_path) / f"verify-{_utc_now_iso()}.jsonl"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    def _verify_embed(text: str) -> list[float]:
        probe = Chunk(id="__verify__", text=text, source="__verify__", section="", page=1)
        vecs = active_embed([probe], settings)
        return vecs[0] if vecs else []

    passed, skipped, quarantined, chunks_stored = 0, 0, 0, 0
    prior_sources = {m.source for m in existing_meta.values() if m.source}
    seen_sources: set[str] = set()
    for path, doc_version, superseded in documents:
        seen_sources.add(path.name)
        try:
            doc = active_extract(str(path), doc_version, superseded)
        except Exception as exc:  # noqa: BLE001
            reason = f"extraction failed: {type(exc).__name__}: {exc}"
            skip = {"passed": None, "reason": "not evaluated (extraction failed)", "details": {}}
            _append_jsonl(report_path, {
                "doc_id": derive_doc_id(path.name), "source": path.name, "passed": False,
                "checks": {
                    "quality": {"passed": False, "reason": reason, "details": {}},
                    "completeness": dict(skip), "recency": dict(skip), "uniqueness": dict(skip),
                },
                "quarantine_reason": reason, "docs_to_archive": [], "skipped": False,
            })
            if path.exists():
                shutil.move(str(path), str(Path(settings.quarantine_dir) / path.name))
            quarantined += 1
            log("quarantined", source=path.name, reason=reason)
            continue
        seen_sources.add(getattr(doc, "source", None) or path.name)
        from .verify import file_completeness_issue

        full_text = "\n".join(p.text for p in doc.pages)
        doc_vec = None
        if full_text.strip():
            try:
                doc_vec = _verify_embed(full_text)
            except Exception:  # noqa: BLE001
                doc_vec = None
        vr = verify_document(
            doc,
            existing_meta,
            settings.verify_near_dup_threshold,
            embed_fn=_verify_embed,
            doc_embedding=doc_vec,
            completeness_issue=file_completeness_issue(path),
        )
        _append_jsonl(report_path, vr.model_dump())
        if not vr.passed:
            # Legit prior-quarantine / failed-doc handling: move to quarantine and skip indexing.
            if path.exists():
                shutil.move(str(path), str(Path(settings.quarantine_dir) / path.name))
            quarantined += 1
            continue
        if vr.skipped:
            skipped += 1
            continue

        if chroma_client is not None:
            try:
                chroma_client.get_collection(settings.collection).delete(
                    where={"source": getattr(doc, "source", None) or path.name})
            except Exception:  # noqa: BLE001
                pass

        cleaned = clean(doc)
        cleaned.content_hash = doc.content_hash
        cleaned.title = doc.title
        cleaned.page_count = doc.page_count

        pieces = chunk(cleaned, settings.chunk_size, settings.chunk_overlap)
        for piece in pieces:
            piece.content_hash = doc.content_hash
            piece.title = doc.title
            piece.page_count = doc.page_count
        log("chunked", source=path.name, chunks=len(pieces))

        if pieces:
            vectors = active_embed(pieces, settings)
            stored = active_store(pieces, vectors, settings)
            chunks_stored += stored

        # Record in existing_meta ONLY after verification and chunk/embed/store succeed.
        passed += 1
        existing_meta[vr.doc_id] = _doc_meta(doc, vr.doc_id)
        if doc_vec is not None:
            existing_meta[vr.doc_id].embedding = doc_vec
        for old_id in vr.docs_to_archive:
            old = existing_meta.get(old_id)
            old_source = old.source if old and old.source else None
            if chroma_client is None or not old_source:
                continue
            try:
                col = chroma_client.get_collection(settings.collection)
                got = col.get(where={"source": old_source}, include=["metadatas"])
                ids = list(got.get("ids") or [])
                if ids:
                    col.update(ids=ids, metadatas=[{**m, "superseded": True} for m in got["metadatas"]])
                    log("archived_superseded", source=old_source, superseded_by=path.name, chunks=len(ids))
            except Exception:  # noqa: BLE001
                pass
            src_file = Path(settings.corpus_dir) / old_source
            if src_file.exists():
                archive_dir = Path(settings.quarantine_dir).parent / "archive"
                archive_dir.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src_file), str(archive_dir / old_source))

    orphan_sources = sorted(prior_sources - seen_sources)
    if chroma_client is not None and orphan_sources:
        try:
            chroma_client.get_collection(settings.collection).delete(
                where={"$and": [{"source": {"$in": orphan_sources}}, {"superseded": False}]})
            log("deleted_missing_documents", sources=orphan_sources)
        except Exception:  # noqa: BLE001
            pass

    log(
        "verify_summary",
        total=len(documents),
        passed=passed,
        skipped=skipped,
        quarantined=quarantined,
        chunks_stored=chunks_stored,
        report=str(report_path),
    )
    return chunks_stored


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the RAHBAR index, then exit.")
    parser.add_argument("--dummy", action="store_true", help="write three fake chunks")
    args = parser.parse_args()
    settings = get_settings()
    log("indexer starting", dummy=args.dummy, embed_model=settings.embed_model,
        collection=settings.collection, chroma=f"{settings.chroma_host}:{settings.chroma_port}",
        pod=os.environ.get("HOSTNAME", "-"))
    started = time.perf_counter()
    try:
        if args.dummy:
            from .dummy import write_dummy_index
            from .store import get_client

            count = write_dummy_index(settings, get_client(settings))
        else:
            count = run_pipeline(settings)
    except NotImplementedError as exc:
        log("indexer stage not implemented yet", error=str(exc))
        return 2
    log("indexer finished", chunks=count, seconds=round(time.perf_counter() - started, 1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
