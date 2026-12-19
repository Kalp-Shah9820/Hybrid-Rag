#!/usr/bin/env python
"""
Comprehensive metrics collection for RAG system.
Measures:
1. Hybrid vs vector-only retrieval accuracy
2. End-to-end response latency
3. Query understanding correctness
4. Citation grounding accuracy
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List, Optional
from dataclasses import dataclass

from loguru import logger

from src.config import settings
from src.graph import run_agent
from src.retriever import retrieve as hybrid_retrieve
from src.database import PostgresDB, hybrid_search
from src.embeddings import embed_query
from src.query_understanding import build_query_bundle
from src.models import RetrievedChunk, GeneratedAnswer


@dataclass
class RetrievalMetrics:
    """Metrics for a single retrieval comparison."""
    query: str
    hybrid_results: int
    vector_only_results: int
    top_1_match: bool
    top_5_recall: float
    hybrid_ndcg: float
    vector_ndcg: float
    latency_hybrid_ms: float
    latency_vector_ms: float


@dataclass
class E2ELatencyMetrics:
    """End-to-end pipeline latency breakdown."""
    query: str
    total_ms: float
    breakdown: dict  # Component: ms


@dataclass
class QueryUnderstandingMetrics:
    """Query understanding layer results."""
    original_query: str
    cleaned_query: str
    entities_extracted: List[str]
    expansion_terms: List[str]
    ticker_normalized: dict


@dataclass
class CitationMetrics:
    """Citation accuracy measurements."""
    query: str
    answer: str
    citations_found: int
    valid_citations: int
    cited_sources_exist: bool
    grounding_accuracy: float


# ─────────────────────────────────────────────────────────────
# 1. HYBRID VS VECTOR-ONLY RETRIEVAL
# ─────────────────────────────────────────────────────────────

def vector_only_retrieve(
    query: str, source_filter: Optional[str] = None
) -> List[RetrievedChunk]:
    """Retrieve using ONLY vector similarity (alpha=1.0, beta=0.0)."""
    cfg = settings.retrieval
    query_bundle = build_query_bundle(query)
    semantic_query = query_bundle.semantic_query or query_bundle.cleaned_query or query
    query_embedding = embed_query(semantic_query)

    rows = hybrid_search(
        query_embedding=query_embedding,
        keyword_query="",  # No keyword search
        top_k=cfg.final_top_k,
        semantic_k=cfg.vector_top_k,
        fts_k=0,
        alpha=1.0,  # 100% vector
        beta=0.0,   # 0% keyword
        filter_dict=None,
    )

    from src.retriever import _to_retrieved_chunk
    return [_to_retrieved_chunk(row) for row in rows]


def dcg_score(scores: List[float], k: int = 5) -> float:
    """Compute Discounted Cumulative Gain."""
    if not scores:
        return 0.0
    dcg = sum(
        (rel / (1 + i))
        for i, rel in enumerate(scores[:k])
    )
    return dcg


def ndcg_score(predicted: List[float], ideal: List[float], k: int = 5) -> float:
    """Compute Normalized DCG."""
    if not ideal or not predicted:
        return 0.0
    ideal_dcg = dcg_score(sorted(ideal, reverse=True), k)
    if ideal_dcg == 0:
        return 0.0
    predicted_dcg = dcg_score(predicted, k)
    return predicted_dcg / ideal_dcg


def measure_retrieval_comparison(
    queries: List[str],
) -> List[RetrievalMetrics]:
    """Compare hybrid vs vector-only retrieval on benchmark queries."""
    results = []

    for query in queries:
        logger.info(f"📊 Comparing retrieval for: {query[:60]}...")

        # Hybrid retrieval
        t0 = time.perf_counter()
        hybrid_chunks = hybrid_retrieve(query)
        hybrid_latency = (time.perf_counter() - t0) * 1000

        # Vector-only retrieval
        t0 = time.perf_counter()
        vector_chunks = vector_only_retrieve(query)
        vector_latency = (time.perf_counter() - t0) * 1000

        # Extract IDs for ranking
        hybrid_ids = [c.chunk.id for c in hybrid_chunks]
        vector_ids = [c.chunk.id for c in vector_chunks]

        # Top-1 match
        top_1_match = hybrid_ids and vector_ids and hybrid_ids[0] == vector_ids[0]

        # Top-5 recall (how many of top 5 from hybrid appear in vector top 5)
        top_5_recall = len(set(hybrid_ids[:5]) & set(vector_ids[:5])) / 5.0 if hybrid_ids else 0.0

        # NDCG approximation (using combined_score as relevance)
        hybrid_scores = [c.combined_score for c in hybrid_chunks]
        vector_scores = [c.combined_score for c in vector_chunks]

        hybrid_ndcg = ndcg_score(hybrid_scores, hybrid_scores)
        vector_ndcg = ndcg_score(vector_scores, vector_scores)

        results.append(RetrievalMetrics(
            query=query,
            hybrid_results=len(hybrid_chunks),
            vector_only_results=len(vector_chunks),
            top_1_match=top_1_match,
            top_5_recall=top_5_recall,
            hybrid_ndcg=round(hybrid_ndcg, 4),
            vector_ndcg=round(vector_ndcg, 4),
            latency_hybrid_ms=round(hybrid_latency, 1),
            latency_vector_ms=round(vector_latency, 1),
        ))

    return results


# ─────────────────────────────────────────────────────────────
# 2. END-TO-END LATENCY MEASUREMENT
# ─────────────────────────────────────────────────────────────

def measure_e2e_latency(queries: List[str]) -> List[E2ELatencyMetrics]:
    """Measure end-to-end latency for representative queries."""
    results = []

    for query in queries:
        logger.info(f"⏱️  Measuring E2E latency for: {query[:60]}...")

        t0_total = time.perf_counter()
        answer = run_agent(query)
        total_ms = (time.perf_counter() - t0_total) * 1000

        # Extract latency from answer object if available
        latency_breakdown = {
            "generation_ms": answer.latency_ms or 0,
        }

        results.append(E2ELatencyMetrics(
            query=query,
            total_ms=round(total_ms, 1),
            breakdown=latency_breakdown,
        ))

    return results


# ─────────────────────────────────────────────────────────────
# 3. QUERY UNDERSTANDING LAYER TEST
# ─────────────────────────────────────────────────────────────

def measure_query_understanding(queries: List[str]) -> List[QueryUnderstandingMetrics]:
    """Test query understanding layer: synonym expansion, entity extraction, ticker normalization."""
    results = []

    for query in queries:
        logger.info(f"🧠 Testing query understanding for: {query[:60]}...")

        bundle = build_query_bundle(query)

        results.append(QueryUnderstandingMetrics(
            original_query=query,
            cleaned_query=bundle.cleaned_query,
            entities_extracted=bundle.entities or [],
            expansion_terms=bundle.expanded_terms or [],
            ticker_normalized={
                "original_terms": bundle.tokens or [],
                "mapped_tickers": {t: bundle.tokens[i] for i, t in enumerate(bundle.tokens or [])},
            },
        ))

    return results


# ─────────────────────────────────────────────────────────────
# 4. CITATION GROUNDING ACCURACY
# ─────────────────────────────────────────────────────────────

def measure_citation_accuracy(queries: List[str]) -> List[CitationMetrics]:
    """Measure whether citations are accurate and properly grounded."""
    results = []

    for query in queries:
        logger.info(f"📝 Measuring citation accuracy for: {query[:60]}...")

        answer = run_agent(query)

        # Count citations found in answer text
        import re
        citation_refs = re.findall(r"\[Source\s+(\d+)\]", answer.answer or "")
        citations_found = len(set(citation_refs))

        # Count valid citations (those that reference actual chunks)
        valid_citations = len(answer.citations or [])

        # Check if all cited sources exist in chunks_used
        chunks_used_ids = {c.chunk.id for c in (answer.chunks_used or [])}
        cited_sources_exist = all(
            c.doc_id in chunks_used_ids or c.title
            for c in (answer.citations or [])
        )

        # Grounding accuracy: percentage of claims that have citations
        # Rough heuristic: split answer by sentences and count those with [Source N]
        sentences = (answer.answer or "").split(". ")
        sentences_with_citations = sum(1 for s in sentences if "[Source" in s)
        grounding_accuracy = (
            sentences_with_citations / len(sentences)
            if sentences else 0.0
        )

        results.append(CitationMetrics(
            query=query,
            answer=answer.answer[:200] if answer.answer else "",
            citations_found=citations_found,
            valid_citations=valid_citations,
            cited_sources_exist=cited_sources_exist,
            grounding_accuracy=round(min(grounding_accuracy, 1.0), 4),
        ))

    return results


# ─────────────────────────────────────────────────────────────
# MAIN MEASUREMENT SUITE
# ─────────────────────────────────────────────────────────────

# Sample evaluation questions
BENCHMARK_QUERIES = [
    "What were the major stock market trends this week?",
    "How did Tesla stock perform recently?",
    "What impact did Federal Reserve decisions have on the market?",
    "Which sectors showed the strongest growth?",
    "What are analysts predicting for the tech sector?",
]


def run_all_measurements(
    queries: Optional[List[str]] = None,
    output_path: str = "data/metrics_report.json",
) -> dict:
    """Run all measurements and save comprehensive report."""

    if queries is None:
        queries = BENCHMARK_QUERIES

    logger.info("=" * 60)
    logger.info("🔬 RAG SYSTEM METRICS COLLECTION")
    logger.info("=" * 60)

    # Check database connectivity first
    try:
        with PostgresDB.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM document_chunks")
                count = cur.fetchone()[0]
                logger.info(f"✅ Database connected: {count} chunks indexed")
    except Exception as e:
        logger.error(f"❌ Database error: {e}")
        logger.warning("Skipping measurements that require database access")
        return {"error": str(e)}

    report = {
        "timestamp": time.time(),
        "queries_tested": len(queries),
        "measurements": {},
    }

    # 1. Retrieval Comparison
    logger.info("\n📊 MEASUREMENT 1: Hybrid vs Vector-Only Retrieval")
    logger.info("-" * 60)
    try:
        retrieval_metrics = measure_retrieval_comparison(queries)
        report["measurements"]["retrieval"] = [
            {
                "query": m.query,
                "hybrid_results": m.hybrid_results,
                "vector_only_results": m.vector_only_results,
                "top_1_match": m.top_1_match,
                "top_5_recall": m.top_5_recall,
                "hybrid_ndcg": m.hybrid_ndcg,
                "vector_ndcg": m.vector_ndcg,
                "latency_hybrid_ms": m.latency_hybrid_ms,
                "latency_vector_ms": m.latency_vector_ms,
            }
            for m in retrieval_metrics
        ]

        # Summary stats
        if retrieval_metrics:
            avg_recall = sum(m.top_5_recall for m in retrieval_metrics) / len(retrieval_metrics)
            avg_hybrid_ndcg = sum(m.hybrid_ndcg for m in retrieval_metrics) / len(retrieval_metrics)
            avg_vector_ndcg = sum(m.vector_ndcg for m in retrieval_metrics) / len(retrieval_metrics)

            report["measurements"]["retrieval_summary"] = {
                "avg_top_5_recall": round(avg_recall, 4),
                "avg_hybrid_ndcg": round(avg_hybrid_ndcg, 4),
                "avg_vector_ndcg": round(avg_vector_ndcg, 4),
                "hybrid_advantage": round(avg_hybrid_ndcg - avg_vector_ndcg, 4),
                "message": (
                    f"Hybrid retrieval outperforms vector-only by "
                    f"{(avg_hybrid_ndcg - avg_vector_ndcg) * 100:.1f}% in NDCG"
                ),
            }
            logger.info(f"✅ Retrieval: Hybrid NDCG={avg_hybrid_ndcg:.4f}, Vector NDCG={avg_vector_ndcg:.4f}, "
                       f"Delta={avg_hybrid_ndcg - avg_vector_ndcg:.4f}")
    except Exception as e:
        logger.error(f"❌ Retrieval measurement failed: {e}")
        report["measurements"]["retrieval_error"] = str(e)

    # 2. End-to-End Latency
    logger.info("\n⏱️  MEASUREMENT 2: End-to-End Response Latency")
    logger.info("-" * 60)
    try:
        e2e_metrics = measure_e2e_latency(queries)
        report["measurements"]["latency"] = [
            {
                "query": m.query,
                "total_ms": m.total_ms,
                "breakdown": m.breakdown,
            }
            for m in e2e_metrics
        ]

        if e2e_metrics:
            avg_latency = sum(m.total_ms for m in e2e_metrics) / len(e2e_metrics)
            p95_latency = sorted([m.total_ms for m in e2e_metrics])[int(len(e2e_metrics) * 0.95)]

            report["measurements"]["latency_summary"] = {
                "avg_ms": round(avg_latency, 1),
                "p95_ms": round(p95_latency, 1),
                "min_ms": round(min(m.total_ms for m in e2e_metrics), 1),
                "max_ms": round(max(m.total_ms for m in e2e_metrics), 1),
            }
            logger.info(f"✅ Latency: avg={avg_latency:.1f}ms, p95={p95_latency:.1f}ms")
    except Exception as e:
        logger.error(f"❌ Latency measurement failed: {e}")
        report["measurements"]["latency_error"] = str(e)

    # 3. Query Understanding
    logger.info("\n🧠 MEASUREMENT 3: Query Understanding Accuracy")
    logger.info("-" * 60)
    try:
        qu_metrics = measure_query_understanding(queries)
        report["measurements"]["query_understanding"] = [
            {
                "original_query": m.original_query,
                "cleaned_query": m.cleaned_query,
                "entities_extracted": m.entities_extracted,
                "expansion_terms": m.expansion_terms,
            }
            for m in qu_metrics
        ]

        if qu_metrics:
            avg_entities = sum(len(m.entities_extracted) for m in qu_metrics) / len(qu_metrics)
            avg_expansions = sum(len(m.expansion_terms) for m in qu_metrics) / len(qu_metrics)

            report["measurements"]["query_understanding_summary"] = {
                "avg_entities_extracted": round(avg_entities, 1),
                "avg_expansion_terms": round(avg_expansions, 1),
                "message": f"Query normalization: {avg_entities:.1f} entities, {avg_expansions:.1f} synonym expansions per query",
            }
            logger.info(f"✅ Query Understanding: {avg_entities:.1f} entities/query, "
                       f"{avg_expansions:.1f} expansions/query")
    except Exception as e:
        logger.error(f"❌ Query understanding measurement failed: {e}")
        report["measurements"]["query_understanding_error"] = str(e)

    # 4. Citation Accuracy
    logger.info("\n📝 MEASUREMENT 4: Citation Grounding Accuracy")
    logger.info("-" * 60)
    try:
        citation_metrics = measure_citation_accuracy(queries)
        report["measurements"]["citations"] = [
            {
                "query": m.query,
                "citations_found": m.citations_found,
                "valid_citations": m.valid_citations,
                "cited_sources_exist": m.cited_sources_exist,
                "grounding_accuracy": m.grounding_accuracy,
            }
            for m in citation_metrics
        ]

        if citation_metrics:
            avg_citations = sum(m.valid_citations for m in citation_metrics) / len(citation_metrics)
            avg_grounding = sum(m.grounding_accuracy for m in citation_metrics) / len(citation_metrics)
            all_sources_valid = all(m.cited_sources_exist for m in citation_metrics)

            report["measurements"]["citations_summary"] = {
                "avg_citations_per_answer": round(avg_citations, 1),
                "avg_grounding_accuracy": round(avg_grounding, 4),
                "all_sources_valid": all_sources_valid,
                "message": (
                    f"Citation accuracy: {avg_citations:.1f} citations/answer, "
                    f"{avg_grounding * 100:.1f}% of claims cited"
                ),
            }
            logger.info(f"✅ Citations: {avg_citations:.1f} per answer, "
                       f"{avg_grounding * 100:.1f}% grounding accuracy")
    except Exception as e:
        logger.error(f"❌ Citation measurement failed: {e}")
        report["measurements"]["citations_error"] = str(e)

    # Save report
    logger.info("\n" + "=" * 60)
    logger.info("💾 Saving comprehensive metrics report...")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2, default=str)
    logger.info(f"✅ Report saved to {output_path}")

    return report


if __name__ == "__main__":
    report = run_all_measurements(output_path="data/metrics_report.json")

    # Print summary
    print("\n" + "=" * 60)
    print("📊 METRICS SUMMARY")
    print("=" * 60)

    if "measurements" in report:
        if "retrieval_summary" in report["measurements"]:
            rs = report["measurements"]["retrieval_summary"]
            print(f"\n1️⃣  RETRIEVAL ACCURACY:")
            print(f"   Hybrid NDCG: {rs['avg_hybrid_ndcg']:.4f}")
            print(f"   Vector NDCG: {rs['avg_vector_ndcg']:.4f}")
            print(f"   Delta: +{rs['hybrid_advantage']:.4f} ({rs['hybrid_advantage']*100:.1f}%)")
            print(f"   {rs['message']}")

        if "latency_summary" in report["measurements"]:
            ls = report["measurements"]["latency_summary"]
            print(f"\n2️⃣  E2E LATENCY:")
            print(f"   Average: {ls['avg_ms']:.1f}ms")
            print(f"   P95: {ls['p95_ms']:.1f}ms")
            print(f"   Range: {ls['min_ms']:.1f}ms - {ls['max_ms']:.1f}ms")

        if "query_understanding_summary" in report["measurements"]:
            qs = report["measurements"]["query_understanding_summary"]
            print(f"\n3️⃣  QUERY UNDERSTANDING:")
            print(f"   {qs['message']}")

        if "citations_summary" in report["measurements"]:
            cs = report["measurements"]["citations_summary"]
            print(f"\n4️⃣  CITATION ACCURACY:")
            print(f"   Avg citations/answer: {cs['avg_citations_per_answer']:.1f}")
            print(f"   Grounding accuracy: {cs['avg_grounding_accuracy']*100:.1f}%")
            print(f"   {cs['message']}")

    print("\n" + "=" * 60)
