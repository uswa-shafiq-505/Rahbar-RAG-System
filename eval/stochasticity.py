"""Two-run stochasticity / seed stability check (Assignment 03 Part B5).

Runs retrieval (Part B3) and end-to-end (Part B4) evaluations twice with a fixed
LLM_SEED (default 42) and verifies that metric deltas remain within tolerance.

Run from repository root:
    python -m eval.stochasticity --api-url http://localhost:8000 --golden eval/golden.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from eval.component_retrieval import evaluate_retrieval, make_ollama_embed_fn
from eval.e2e_answers import (
    DEFAULT_API_URL,
    DEFAULT_GOLDEN_PATH,
    DEFAULT_LABELS_PATH,
    DEFAULT_LLM_MODEL,
    DEFAULT_OLLAMA_URL,
    JudgeFn,
    evaluate_e2e,
)

DEFAULT_OUT_DIR = Path("eval/results")
DEFAULT_SEED = 42
DEFAULT_TOLERANCE = 0.02

COMPARED_METRICS = (
    "recall_at_5",
    "mrr",
    "ndcg_at_5",
    "faithfulness",
    "abstention_correctness",
    "citation_validity",
    "latency_p50",
    "latency_p95",
)


def make_seeded_judge_fn(
    ollama_url: str,
    model: str,
    seed: int = DEFAULT_SEED,
    http_client: Any | None = None,
) -> JudgeFn:
    """Build an Ollama LLM-as-judge callable with deterministic temperature=0.0 and seed."""
    endpoint = f"{ollama_url.rstrip('/')}/api/generate"

    def _judge(question: str, evidence: str, answer: str) -> tuple[bool | None, str]:
        prompt = (
            "You are a strict judge. Given EVIDENCE and ANSWER, reply JSON only:\n"
            "{faithful: bool, reason: string}. Faithful means every claim in ANSWER is\n"
            "directly supported by EVIDENCE. Do not be lenient.\n\n"
            f"QUESTION:\n{question}\n\n"
            f"EVIDENCE:\n{evidence}\n\n"
            f"ANSWER:\n{answer}"
        )
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.0, "seed": int(seed)},
        }
        owned_client = http_client is None
        client = http_client if http_client is not None else httpx.Client(timeout=120.0)
        try:
            for attempt in range(2):
                try:
                    resp = client.post(endpoint, json=payload, timeout=120.0)
                    resp.raise_for_status()
                    data = resp.json()
                    raw = data.get("response") if isinstance(data, dict) else None
                    if not isinstance(raw, str):
                        if attempt == 0:
                            continue
                        return None, "judge missing response string"
                    parsed = json.loads(raw)
                    if isinstance(parsed, dict) and isinstance(parsed.get("faithful"), bool):
                        return bool(parsed["faithful"]), str(parsed.get("reason") or "")
                    if attempt == 0:
                        continue
                    return None, "judge JSON missing boolean 'faithful'"
                except (json.JSONDecodeError, httpx.HTTPError, ValueError, TypeError) as exc:
                    if attempt == 0:
                        continue
                    return None, f"judge failed: {exc}"
            return None, "judge failed"
        finally:
            if owned_client:
                client.close()

    return _judge


def _run_once(
    *,
    golden_path: Path,
    chroma_client: Any,
    collection_name: str,
    embed_fn: Any,
    embed_model: str,
    api_url: str,
    http_client: Any | None,
    judge_fn: JudgeFn | None,
    labels_path: Path | None,
    ollama_url: str,
    llm_model: str,
    skip_judge: bool,
    seed: int,
) -> dict[str, float]:
    prev_seed = os.environ.get("LLM_SEED")
    os.environ["LLM_SEED"] = str(seed)
    try:
        comp = evaluate_retrieval(
            golden_path=golden_path,
            chroma_client=chroma_client,
            collection_name=collection_name,
            embed_fn=embed_fn,
            embed_model=embed_model,
        )
        active_judge = judge_fn
        if active_judge is None and not skip_judge:
            active_judge = make_seeded_judge_fn(ollama_url, llm_model, seed=seed, http_client=http_client)
        e2e = evaluate_e2e(
            golden_path=golden_path,
            api_url=api_url,
            http_client=http_client,
            judge_fn=active_judge,
            labels_path=labels_path,
            ollama_url=ollama_url,
            model=llm_model,
            skip_judge=skip_judge,
        )
    finally:
        if prev_seed is None:
            os.environ.pop("LLM_SEED", None)
        else:
            os.environ["LLM_SEED"] = prev_seed

    cm = comp.get("metrics") or {}
    return {
        "recall_at_5": float(cm.get("recall_at_5", 0.0)),
        "mrr": float(cm.get("mrr", 0.0)),
        "ndcg_at_5": float(cm.get("ndcg_at_5", 0.0)),
        "faithfulness": float(e2e.get("faithfulness", 0.0)),
        "abstention_correctness": float(e2e.get("abstention_correctness", 0.0)),
        "citation_validity": float(e2e.get("citation_validity", 0.0)),
        "latency_p50": float(e2e.get("latency_p50", 0.0)),
        "latency_p95": float(e2e.get("latency_p95", 0.0)),
    }


def compare_runs(
    run1: dict[str, float],
    run2: dict[str, float],
    tolerance: float = DEFAULT_TOLERANCE,
) -> tuple[dict[str, dict[str, Any]], bool]:
    """Compare run1 and run2 metrics against abs_diff <= tolerance."""
    comparison: dict[str, dict[str, Any]] = {}
    all_pass = True
    for key in COMPARED_METRICS:
        v1 = round(float(run1.get(key, 0.0)), 6)
        v2 = round(float(run2.get(key, 0.0)), 6)
        diff = round(abs(v1 - v2), 6)
        passed = diff <= tolerance
        if not passed:
            all_pass = False
        comparison[key] = {
            "run1": v1,
            "run2": v2,
            "abs_diff": diff,
            "pass": passed,
        }
    return comparison, all_pass


def evaluate_stochasticity(
    *,
    golden_path: Path = DEFAULT_GOLDEN_PATH,
    chroma_client: Any,
    collection_name: str = "rahbar",
    embed_fn: Any,
    embed_model: str = "nomic-embed-text",
    api_url: str = DEFAULT_API_URL,
    http_client: Any | None = None,
    judge_fn: JudgeFn | None = None,
    labels_path: Path | None = DEFAULT_LABELS_PATH,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    llm_model: str = DEFAULT_LLM_MODEL,
    skip_judge: bool = False,
    seed: int = DEFAULT_SEED,
    tolerance: float = DEFAULT_TOLERANCE,
) -> dict[str, Any]:
    """Run B3 + B4 twice under the same seed and return variance report."""
    run1 = _run_once(
        golden_path=golden_path,
        chroma_client=chroma_client,
        collection_name=collection_name,
        embed_fn=embed_fn,
        embed_model=embed_model,
        api_url=api_url,
        http_client=http_client,
        judge_fn=judge_fn,
        labels_path=labels_path,
        ollama_url=ollama_url,
        llm_model=llm_model,
        skip_judge=skip_judge,
        seed=seed,
    )
    run2 = _run_once(
        golden_path=golden_path,
        chroma_client=chroma_client,
        collection_name=collection_name,
        embed_fn=embed_fn,
        embed_model=embed_model,
        api_url=api_url,
        http_client=http_client,
        judge_fn=judge_fn,
        labels_path=labels_path,
        ollama_url=ollama_url,
        llm_model=llm_model,
        skip_judge=skip_judge,
        seed=seed,
    )
    metrics, all_pass = compare_runs(run1, run2, tolerance=tolerance)
    return {
        "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": seed,
        "tolerance": tolerance,
        "collection": collection_name,
        "pass": all_pass,
        "metrics": metrics,
    }


def write_results(report: dict[str, Any], out_dir: Path = DEFAULT_OUT_DIR) -> Path:
    """Create out_dir if needed and write timestamped stochasticity_<UTC>.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ts_slug = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = out_dir / f"stochasticity_{ts_slug}.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return out_path


def format_summary_table(report: dict[str, Any]) -> str:
    """Render a readable comparison table across run1 and run2."""
    lines = [
        f"=== Stochasticity Check (Part B5, seed={report['seed']}, tol={report['tolerance']}) ===",
        f"{'Metric':<24} {'Run 1':>10} {'Run 2':>10} {'Abs Diff':>10} {'Status':>8}",
        f"{'-'*24} {'-'*10} {'-'*10} {'-'*10} {'-'*8}",
    ]
    for name, vals in report["metrics"].items():
        status = "PASS" if vals["pass"] else "FAIL"
        lines.append(
            f"{name:<24} {vals['run1']:>10.4f} {vals['run2']:>10.4f} {vals['abs_diff']:>10.4f} {status:>8}"
        )
    lines.append(f"Overall: {'PASS' if report['pass'] else 'FAIL'}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Part B5 two-run stochasticity check.")
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--api-url", default=os.environ.get("API_URL", DEFAULT_API_URL))
    parser.add_argument("--chroma-host", default=os.environ.get("CHROMA_HOST", "localhost"))
    parser.add_argument("--chroma-port", type=int, default=int(os.environ.get("CHROMA_PORT", "8000")))
    parser.add_argument("--collection", default=os.environ.get("CHROMA_COLLECTION", "rahbar"))
    parser.add_argument("--embed-model", default=os.environ.get("EMBED_MODEL", "nomic-embed-text"))
    parser.add_argument("--ollama-url", default=os.environ.get("OLLAMA_URL", DEFAULT_OLLAMA_URL))
    parser.add_argument("--model", default=os.environ.get("LLM_MODEL", DEFAULT_LLM_MODEL))
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS_PATH)
    parser.add_argument("--skip-judge", action="store_true")
    parser.add_argument("--seed", type=int, default=int(os.environ.get("LLM_SEED", str(DEFAULT_SEED))))
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    args = parser.parse_args(argv)

    import chromadb

    client = chromadb.HttpClient(host=args.chroma_host, port=args.chroma_port)
    embed_fn = make_ollama_embed_fn(args.embed_model, args.ollama_url)
    report = evaluate_stochasticity(
        golden_path=args.golden,
        chroma_client=client,
        collection_name=args.collection,
        embed_fn=embed_fn,
        embed_model=args.embed_model,
        api_url=args.api_url,
        labels_path=args.labels,
        ollama_url=args.ollama_url,
        llm_model=args.model,
        skip_judge=args.skip_judge,
        seed=args.seed,
        tolerance=args.tolerance,
    )
    out_path = write_results(report, out_dir=args.out)
    print(format_summary_table(report))
    print(f"Report written: {out_path}")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
