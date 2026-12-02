"""Check how identical tool documentation affects the scaling Recall@5.

Run after 01_prepare_data.py. The script reads its sampled queries/tools and
the archived rankings in results.zip; no model inference or GPU is required.
"""

import argparse
import csv
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=HERE / "data")
    parser.add_argument("--results-zip", type=Path, default=HERE / "results.zip")
    args = parser.parse_args()

    tools_path = args.data_dir / "tools.jsonl"
    queries_path = args.data_dir / "queries_sample.jsonl"
    for path in (tools_path, queries_path, args.results_zip):
        if not path.is_file():
            parser.error(f"Missing {path}. Run 01_prepare_data.py first.")

    docs = {row["id"]: row["text"] for row in read_jsonl(tools_path)}
    queries = {row["id"]: set(row["gold"]) for row in read_jsonl(queries_path)}
    if len(docs) != 44_453 or len(queries) != 1_000:
        raise ValueError("Tool/query counts differ from the manuscript's run")

    ids_by_doc = defaultdict(set)
    for tool_id, document in docs.items():
        ids_by_doc[document].add(tool_id)
    duplicate_gold_queries = {
        query_id for query_id, gold in queries.items()
        if any(ids_by_doc[docs[tool_id]] - gold for tool_id in gold)
    }

    per_query = defaultdict(list)
    changed_rows = 0
    row_count = 0
    with zipfile.ZipFile(args.results_zip) as archive:
        with archive.open("results/retrieval.jsonl") as raw:
            for line in io.TextIOWrapper(raw, encoding="utf-8"):
                if not line.strip():
                    continue
                row = json.loads(line)
                query_id = row["qid"]
                gold = queries[query_id]
                top_five = row["top10"][:5]
                strict = len(gold.intersection(top_five)) / len(gold)
                if abs(strict - row["recall@5"]) > 1e-9:
                    raise ValueError(f"Stored Recall@5 mismatch for {query_id}")
                top_docs = {docs[tool_id] for tool_id in top_five}
                alias_aware = sum(docs[tool_id] in top_docs for tool_id in gold) / len(gold)
                changed_rows += alias_aware > strict
                size = row["pool"].split("_", 1)[0]
                per_query[(row["method"], size, query_id)].append((strict, alias_aware))
                row_count += 1

    if row_count != 60_000:
        raise ValueError(f"Expected 60,000 retrieval rows, found {row_count}")
    by_condition = defaultdict(list)
    for (method, size, _query_id), draws in per_query.items():
        by_condition[(method, size)].append((
            sum(strict for strict, _ in draws) / len(draws),
            sum(alias for _, alias in draws) / len(draws),
        ))

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["method", "library_size", "strict_recall5", "alias_recall5", "delta_pp"])
    largest_delta = 0.0
    for (method, size), values in sorted(by_condition.items()):
        if len(values) != 1_000:
            raise ValueError(f"Expected 1,000 queries for {method}/{size}")
        strict = sum(value[0] for value in values) / len(values)
        alias = sum(value[1] for value in values) / len(values)
        delta = 100 * (alias - strict)
        largest_delta = max(largest_delta, delta)
        writer.writerow([method, size, f"{strict:.6f}", f"{alias:.6f}", f"{delta:.6f}"])

    print(output.getvalue(), end="")
    print(f"Identical-document alternatives affect {len(duplicate_gold_queries)} sampled queries.")
    print(f"Changed retrieval rows: {changed_rows} of {row_count}.")
    print(f"Largest change in mean Recall@5: {largest_delta:.1f} percentage points.")


if __name__ == "__main__":
    main()
