"""Recover labeled Top-1 correctness from archived description-rewording results.

Recall@1 is positive exactly when the first retrieved ID is one of the
query's labeled correct IDs. This calculation needs no retriever rerun.
"""

from collections import Counter
import json
from zipfile import ZipFile


METHODS = ("bm25", "dense", "dense_rerank", "dense_toolllm",
           "dense_toolret", "llm_rewrite")


def main():
    with ZipFile("results.zip") as archive:
        rows = [json.loads(line) for line in
                archive.read("results/robustness.jsonl").decode("utf-8").splitlines()
                if line]
    rows = [row for row in rows if row["condition"] == "desc_rewrite"]
    if len(rows) != 6000 or {row["method"] for row in rows} != set(METHODS):
        raise ValueError("Expected 6,000 description-rewording results")
    print("method | n | clean Recall@5 | reworded Recall@5 | "
          "changed Top-1 | clean Top-1 correct | reworded Top-1 correct | "
          "correct-to-correct | correct-to-wrong | wrong-to-correct | "
          "wrong-to-wrong")
    for method in METHODS:
        group = [row for row in rows if row["method"] == method]
        if (len(group) != 1000 or len({row["qid"] for row in group}) != 1000
                or any(row["pert_ok"] != 1 for row in group)):
            raise ValueError(f"Incomplete results for {method}")
        transitions = Counter()
        for row in group:
            clean = int(row["clean_recall@1"] > 0)
            after = int(row["pert_recall@1"] > 0)
            if row["top1_flip"]:
                transitions[(clean, after)] += 1
            elif clean != after:
                raise ValueError(f"Top-1 correctness changed without an ID change: {method}")
        if sum(transitions.values()) != sum(row["top1_flip"] for row in group):
            raise ValueError(f"Top-1 transition counts disagree for {method}")
        print(f"{method} | 1000 | "
              f"{100*sum(r['clean_recall@5'] for r in group)/1000:.1f}% | "
              f"{100*sum(r['pert_recall@5'] for r in group)/1000:.1f}% | "
              f"{sum(r['top1_flip'] for r in group)/10:.1f}% | "
              f"{sum(r['clean_recall@1'] > 0 for r in group)/10:.1f}% | "
              f"{sum(r['pert_recall@1'] > 0 for r in group)/10:.1f}% | "
              f"{transitions[(1, 1)]} | {transitions[(1, 0)]} | "
              f"{transitions[(0, 1)]} | {transitions[(0, 0)]}")


if __name__ == "__main__":
    main()
