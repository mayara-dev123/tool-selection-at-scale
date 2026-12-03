"""Compare random 100-tool pools with BGE-selected hard-negative pools.

The selector is the *untrained* BGE dense retriever's saved full-library
ranking. Evaluation uses BM25 and the separately trained ToolRet retriever.
The latter is evaluated by filtering its saved full-library top 100; the
script refuses a query if that list does not contain five hard-pool tools.

Run after 02_retrieve.py, or pass --results-zip and --hf-root to use the
published result archive and the locally downloaded ToolRet Parquet files.
"""
import argparse
import glob
import json
import os
import zipfile
from collections import defaultdict

import numpy as np

from common import bootstrap_ci, per_query_metrics, read_jsonl
from retrievers import BM25


METHODS = ("bm25", "dense_toolret")
POOL_SIZE = 100


def load_results(path):
    by_query = defaultdict(lambda: defaultdict(dict))
    if path.endswith(".zip"):
        with zipfile.ZipFile(path) as archive:
            with archive.open("results/retrieval.jsonl") as stream:
                rows = (json.loads(line) for line in stream)
                for row in rows:
                    if row["method"] in (*METHODS, "dense") and (
                        row["pool"] == "full_s0" or row["pool"].startswith("100_s")
                    ):
                        by_query[row["qid"]][row["method"]][row["pool"]] = row
    else:
        for row in read_jsonl(path):
            if row["method"] in (*METHODS, "dense") and (
                row["pool"] == "full_s0" or row["pool"].startswith("100_s")
            ):
                by_query[row["qid"]][row["method"]][row["pool"]] = row
    return by_query


def load_data(data_dir, hf_root, query_ids):
    tool_path = os.path.join(data_dir, "tools.jsonl")
    query_path = os.path.join(data_dir, "queries_sample.jsonl")
    if os.path.isfile(tool_path) and os.path.isfile(query_path):
        tools = {row["id"]: row["text"] for row in read_jsonl(tool_path)}
        queries = {row["id"]: row for row in read_jsonl(query_path)}
        return tools, queries

    if not hf_root:
        raise FileNotFoundError("Prepared data missing; provide --hf-root")
    import pyarrow.parquet as pq

    tools = {}
    for path in glob.glob(os.path.join(hf_root, "ToolRet-Tools", "*", "tools*.parquet")):
        for row in pq.read_table(path, columns=["id", "documentation"]).to_pylist():
            tools[row["id"]] = row["documentation"]
    queries = {}
    for path in glob.glob(os.path.join(hf_root, "ToolRet-Queries", "*", "queries*.parquet")):
        for row in pq.read_table(path, columns=["id", "query", "labels"]).to_pylist():
            if row["id"] in query_ids:
                labels = json.loads(row["labels"])
                queries[row["id"]] = {
                    "id": row["id"], "query": row["query"],
                    "gold": [x["id"] for x in labels if float(x.get("relevance", 1)) > 0],
                }
    if len(queries) != len(query_ids):
        raise ValueError(f"Found {len(queries)} of {len(query_ids)} queries")
    return tools, queries


def hard_pool(query, selector_ranking):
    gold = list(dict.fromkeys(query["gold"]))
    if len(gold) > POOL_SIZE:
        raise ValueError(f"Query {query['id']} has more than {POOL_SIZE} gold tools")
    if len(gold) == POOL_SIZE:
        return gold
    seen = set(gold)
    candidates = []
    for tool_id in selector_ranking:
        if tool_id not in seen:
            candidates.append(tool_id)
            seen.add(tool_id)
        if len(candidates) == POOL_SIZE - len(gold):
            break
    if len(candidates) != POOL_SIZE - len(gold):
        raise ValueError(f"Not enough saved BGE candidates for {query['id']}")
    pool = gold + candidates
    if len(pool) != POOL_SIZE or len(set(pool)) != POOL_SIZE:
        raise ValueError(f"Invalid hard pool for {query['id']}")
    return pool


def alias_recall5(ranked, gold, tools):
    """Count an identically documented ID as an alternative gold ID."""
    returned_docs = {tools[tool_id] for tool_id in ranked[:5]}
    return sum(tools[tool_id] in returned_docs for tool_id in set(gold)) / len(set(gold))


def evaluate(by_query, tools, queries):
    tool_ids = list(tools)
    tool_index = {tool_id: i for i, tool_id in enumerate(tool_ids)}
    bm25 = BM25([tools[tool_id] for tool_id in tool_ids])
    details = []
    for qid in sorted(by_query):
        query = queries[qid]
        rows = by_query[qid]
        pool = hard_pool(query, rows["dense"]["full_s0"]["top100"])
        pool_set = set(pool)
        # Keep the original experiment's full-corpus BM25 statistics and
        # float32 score accumulation, then restrict scores to the hard pool.
        bm25_scores = bm25.full_scores(qid, query["query"])[
            [tool_index[tool_id] for tool_id in pool]]
        bm25_ranked = [pool[i] for i in np.argsort(-bm25_scores)[:5]]
        trained_ranked = [t for t in rows["dense_toolret"]["full_s0"]["top100"]
                          if t in pool_set]
        if len(trained_ranked) < 5:
            raise ValueError(f"Saved ToolRet top 100 insufficient for {qid}")
        gold_docs = {tools[t] for t in query["gold"]}
        duplicate = any(tools[t] in gold_docs for t in pool if t not in query["gold"])
        for method, ranked in (("bm25", bm25_ranked), ("dense_toolret", trained_ranked[:5])):
            random_rows = [rows[method][f"100_s{seed}"] for seed in (0, 1, 2)]
            random_mean = float(np.mean([r["recall@5"] for r in random_rows]))
            hard = per_query_metrics(ranked, query["gold"])["recall@5"]
            alias = alias_recall5(ranked, query["gold"], tools)
            details.append({
                "qid": qid, "method": method, "random_mean_recall5": random_mean,
                "hard_recall5": hard, "hard_alias_recall5": alias,
                "difference": hard - random_mean,
                "identical_document_in_hard_pool": duplicate,
            })
    summary = {"queries": len(by_query), "pool_size": POOL_SIZE,
               "selector": "untrained BGE full-library query ranking",
               "hard_pool_identical_document_queries": sum(
                   row["identical_document_in_hard_pool"] for row in details
                   if row["method"] == "bm25"), "methods": {}}
    for method in METHODS:
        subset = [row for row in details if row["method"] == method]
        random_mean = float(np.mean([row["random_mean_recall5"] for row in subset]))
        hard_mean = float(np.mean([row["hard_recall5"] for row in subset]))
        delta, lo, hi = bootstrap_ci([row["difference"] for row in subset], seed=42)
        summary["methods"][method] = {
            "random_mean_recall5": random_mean, "hard_mean_recall5": hard_mean,
            "hard_alias_mean_recall5": float(np.mean([
                row["hard_alias_recall5"] for row in subset])),
            "hard_minus_random": delta, "paired_95pct_ci": [lo, hi],
        }
    return summary, details


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=os.path.join("results", "retrieval.jsonl"))
    parser.add_argument("--hf-root", help="Directory containing ToolRet-Tools and ToolRet-Queries")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output", default=os.path.join("results", "hard_negative_stress_100.json"))
    parser.add_argument("--summary-output", default=os.path.join(
        "tables", "hard_negative_stress_100_summary.json"))
    args = parser.parse_args()
    rows = load_results(args.results)
    tools, queries = load_data(args.data_dir, args.hf_root, set(rows))
    summary, details = evaluate(rows, tools, queries)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as stream:
        json.dump({"summary": summary, "per_query": details}, stream, indent=2)
    os.makedirs(os.path.dirname(args.summary_output) or ".", exist_ok=True)
    with open(args.summary_output, "w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
