"""RAGOps evaluation suite (Assignment 03, Section 3 / Part B6).

Runs module-level (B2), component-level (B3), and end-to-end (B4) evaluations,
checks metrics against config/gate.yaml thresholds, writes <UTC>.json to --out,
and exits 0 iff all threshold checks pass (1 otherwise).
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import os
import sys
import uuid
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]

try:
    from eval.component_retrieval import evaluate_retrieval, make_ollama_embed_fn
    from eval.e2e_answers import evaluate_e2e
    from eval.module_embedding import evaluate_embeddings
except ImportError:  # pragma: no cover - when PYTHONPATH=/app/eval in eval container
    from component_retrieval import evaluate_retrieval, make_ollama_embed_fn  # type: ignore[no-redef]
    from e2e_answers import evaluate_e2e  # type: ignore[no-redef]
    from module_embedding import evaluate_embeddings  # type: ignore[no-redef]

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("ragops.suite")

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GOLDEN_PATH = REPO_ROOT / "eval" / "golden.jsonl"
DEFAULT_PAIRS_PATH = REPO_ROOT / "eval" / "embedding_pairs.yaml"
DEFAULT_LABELS_PATH = REPO_ROOT / "eval" / "fixtures" / "labelled_answers.jsonl"
DEFAULT_GATE_CONFIG = REPO_ROOT / "config" / "gate.yaml"


def _load_gate_thresholds(gate_config: Path) -> dict[str, Any]:
    if not gate_config.exists():
        return {}
    raw = yaml.safe_load(gate_config.read_text(encoding="utf-8")) or {}
    thresholds = raw.get("thresholds")
    return dict(thresholds) if isinstance(thresholds, dict) else {}


def _check_thresholds(metrics: dict[str, float], thresholds: dict[str, Any]) -> tuple[bool, list[str]]:
    failures: list[str] = []
    min_faith = thresholds.get("min_faithfulness")
    if min_faith is not None and metrics.get("faithfulness", 0.0) < float(min_faith):
        failures.append(f"faithfulness {metrics.get('faithfulness', 0.0):.4f} < {float(min_faith):.4f}")

    min_cit = thresholds.get("min_citation_validity")
    if min_cit is not None and metrics.get("citation_validity", 0.0) < float(min_cit):
        failures.append(f"citation_validity {metrics.get('citation_validity', 0.0):.4f} < {float(min_cit):.4f}")

    max_lat = thresholds.get("max_latency_p95_seconds")
    if max_lat is not None and metrics.get("latency_p95", 0.0) > float(max_lat):
        failures.append(f"latency_p95 {metrics.get('latency_p95', 0.0):.2f}s > {float(max_lat):.2f}s")

    min_abs = thresholds.get("min_abstention_correctness")
    if min_abs is not None and str(min_abs) != "baseline":
        if metrics.get("abstention_correctness", 0.0) < float(min_abs):
            failures.append(
                f"abstention_correctness {metrics.get('abstention_correctness', 0.0):.4f} < {float(min_abs):.4f}"
            )
    return (len(failures) == 0), failures


def evaluate_api(
    api_url: str,
    collection: str,
    out_dir: Path,
    *,
    golden_path: Path | None = None,
    pairs_path: Path | None = None,
    labels_path: Path | None = None,
    gate_config: Path | None = None,
    chroma_host: str | None = None,
    chroma_port: int | None = None,
    ollama_url: str | None = None,
    embed_model: str | None = None,
    llm_model: str | None = None,
    seed: int | None = None,
    skip_judge: bool = False,
) -> Path:
    """Run B2 + B3 + B4 evaluations, write standardized <timestamp>.json, return its path."""
    import chromadb

    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc)
    ts_str = ts.strftime("%Y%m%dT%H%M%SZ")
    out_file = out_dir / f"{ts_str}.json"
    run_id = uuid.uuid4().hex

    active_golden = golden_path or Path(os.environ.get("GOLDEN_PATH", str(DEFAULT_GOLDEN_PATH)))
    active_pairs = pairs_path or DEFAULT_PAIRS_PATH
    active_labels = labels_path or DEFAULT_LABELS_PATH
    active_gate = gate_config or DEFAULT_GATE_CONFIG
    active_host = chroma_host or os.environ.get("CHROMA_HOST", "localhost")
    active_port = int(chroma_port or os.environ.get("CHROMA_PORT", "8000"))
    active_ollama = ollama_url or os.environ.get("OLLAMA_URL", "http://localhost:11434")
    active_embed = embed_model or os.environ.get("EMBED_MODEL", "nomic-embed-text")
    active_llm = llm_model or os.environ.get("LLM_MODEL", "llama3.2:3b")
    active_seed = int(seed if seed is not None else os.environ.get("LLM_SEED", "42"))

    log.info("Running Part B2 module embedding evaluation...")
    mod_report = evaluate_embeddings(
        pairs_path=active_pairs,
        embed_model=active_embed,
        ollama_url=active_ollama,
    )

    log.info("Running Part B3 component retrieval evaluation (collection=%s)...", collection)
    client = chromadb.HttpClient(host=active_host, port=active_port)
    embed_fn = make_ollama_embed_fn(active_embed, active_ollama)
    comp_report = evaluate_retrieval(
        golden_path=active_golden,
        chroma_client=client,
        collection_name=collection,
        embed_fn=embed_fn,
        embed_model=active_embed,
    )

    log.info("Running Part B4 end-to-end answer evaluation (api=%s)...", api_url)
    e2e_report = evaluate_e2e(
        golden_path=active_golden,
        api_url=api_url,
        labels_path=active_labels,
        ollama_url=active_ollama,
        model=active_llm,
        skip_judge=skip_judge,
    )

    comp_m = comp_report.get("metrics") or {}
    latency_p50_s = round(float(e2e_report.get("latency_p50", 0.0)) / 1000.0, 4)
    latency_p95_s = round(float(e2e_report.get("latency_p95", 0.0)) / 1000.0, 4)

    metrics: dict[str, float] = {
        "embedding_gap": float(mod_report.get("gap", 0.0)),
        "recall_at_3": float(comp_m.get("recall_at_3", 0.0)),
        "recall_at_5": float(comp_m.get("recall_at_5", 0.0)),
        "mrr": float(comp_m.get("mrr", 0.0)),
        "ndcg_at_5": float(comp_m.get("ndcg_at_5", 0.0)),
        "faithfulness": float(e2e_report.get("faithfulness", 0.0)),
        "citation_validity": float(e2e_report.get("citation_validity", 0.0)),
        "abstention_correctness": float(e2e_report.get("abstention_correctness", 0.0)),
        "latency_p50": latency_p50_s,
        "latency_p95": latency_p95_s,
    }
    thresholds = _load_gate_thresholds(active_gate)
    gate_pass, failures = _check_thresholds(metrics, thresholds)

    summary = {
        **metrics,
        "determinism_pass": bool(mod_report.get("determinism_pass", False)),
        "judge_human_agreement": e2e_report.get("judge_human_agreement"),
        "gate_pass": gate_pass,
        "threshold_failures": failures,
    }

    payload: dict[str, Any] = {
        "timestamp": ts.isoformat(),
        "run_id": run_id,
        "seed": active_seed,
        "meta": {
            "timestamp": ts.isoformat(),
            "run_id": run_id,
            "collection": collection,
            "embed_model": active_embed,
            "index_version": "1",
            "seed": active_seed,
            "git_sha": os.environ.get("GIT_SHA", "dev"),
        },
        "metrics": metrics,
        "module_embedding": mod_report,
        "component_retrieval": comp_report,
        "e2e": e2e_report,
        "summary": summary,
    }

    out_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    log.info("Evaluation suite wrote results to %s (gate_pass=%s)", out_file, gate_pass)
    print(json.dumps(summary, indent=2))
    print(f"Results written to {out_file}")
    return out_file


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run RAGOps 3-level evaluation suite")
    parser.add_argument("--out", type=Path, default=Path("/data/results"), help="Results directory")
    parser.add_argument("--api-url", default=os.environ.get("API_URL", "http://api:8000"), help="Base API URL")
    parser.add_argument("--collection", default=os.environ.get("CHROMA_COLLECTION", "rahbar"), help="Collection name")
    parser.add_argument("--golden", type=Path, default=None, help="Path to golden.jsonl")
    parser.add_argument("--gate-config", type=Path, default=None, help="Path to gate.yaml")
    parser.add_argument("--chroma-host", default=None, help="Chroma host")
    parser.add_argument("--chroma-port", type=int, default=None, help="Chroma port")
    parser.add_argument("--ollama-url", default=None, help="Ollama URL")
    parser.add_argument("--embed-model", default=None, help="Embedding model")
    parser.add_argument("--model", default=None, help="LLM model")
    parser.add_argument("--seed", type=int, default=None, help="Random/LLM seed")
    parser.add_argument("--skip-judge", action="store_true", help="Skip Ollama LLM judge")
    args = parser.parse_args(argv)

    out_file = evaluate_api(
        api_url=args.api_url,
        collection=args.collection,
        out_dir=args.out,
        golden_path=args.golden,
        gate_config=args.gate_config,
        chroma_host=args.chroma_host,
        chroma_port=args.chroma_port,
        ollama_url=args.ollama_url,
        embed_model=args.embed_model,
        llm_model=args.model,
        seed=args.seed,
        skip_judge=args.skip_judge,
    )
    data = json.loads(out_file.read_text(encoding="utf-8"))
    return 0 if data.get("summary", {}).get("gate_pass") else 1


if __name__ == "__main__":
    sys.exit(main())
