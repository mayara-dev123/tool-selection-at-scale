"""Summarize the 1,000 semantically screened query-rewording pairs."""
import os

import config as C
from common import bootstrap_ci, read_jsonl


def main():
    pairs = read_jsonl(os.path.join(C.RESULTS_DIR,
                                    "screened_query_paraphrases.jsonl"))
    if len(pairs) != C.N_QUERIES or len({r["qid"] for r in pairs}) != len(pairs):
        raise ValueError("Expected exactly 1,000 unique screened pairs")
    results = read_jsonl(os.path.join(C.RESULTS_DIR,
                                      "robustness_screened.jsonl"))
    methods = sorted({r["method"] for r in results})
    expected_qids = {r["qid"] for r in pairs}
    if len(methods) != 6 or len(results) != len(methods) * C.N_QUERIES:
        raise ValueError("Expected 6,000 method/query results")
    failures = [r for r in results if r.get("pert_ok") != 1]
    if failures:
        raise ValueError(f"{len(failures)} ranking rows had a failed LLM "
                         "query expansion; rerun before reporting 1,000 pairs")
    print("method | n | clean Recall@5 | reworded Recall@5 | clean Top-1 | "
          "reworded Top-1 | changed Top-1 | correct-to-correct | "
          "correct-to-wrong | wrong-to-correct | wrong-to-wrong | "
          "paired 95% CI for Top-1 correctness change")
    for method in methods:
        rows = [r for r in results if r["method"] == method]
        if (len({r["qid"] for r in rows}) != C.N_QUERIES or
                {r["qid"] for r in rows} != expected_qids or
                any(r["condition"] != "query_paraphrase" for r in rows)):
            raise ValueError(f"Incomplete or unexpected rows for {method}")
        rows.sort(key=lambda r: r["qid"])
        n = len(rows)
        clean = sum(r["clean_top1_correct"] for r in rows)
        after = sum(r["pert_top1_correct"] for r in rows)
        flips = sum(r["top1_flip"] for r in rows)
        clean_recall = sum(r["clean_recall@5"] for r in rows)
        after_recall = sum(r["pert_recall@5"] for r in rows)
        good_good = sum(r["top1_flip"] == 1 and
                        r["clean_top1_correct"] == 1 and
                        r["pert_top1_correct"] == 1 for r in rows)
        good_bad = sum(r["clean_top1_correct"] == 1 and
                       r["pert_top1_correct"] == 0 for r in rows)
        bad_good = sum(r["clean_top1_correct"] == 0 and
                       r["pert_top1_correct"] == 1 for r in rows)
        bad_bad = sum(r["top1_flip"] == 1 and
                      r["clean_top1_correct"] == 0 and
                      r["pert_top1_correct"] == 0 for r in rows)
        if good_good + good_bad + bad_good + bad_bad != flips:
            raise ValueError(f"Top-1 transition counts disagree for {method}")
        changes = [r["pert_top1_correct"] - r["clean_top1_correct"]
                   for r in rows]
        _, lo, hi = bootstrap_ci(changes)
        print(f"{method} | {n} | {100*clean_recall/n:.1f}% | "
              f"{100*after_recall/n:.1f}% | {100*clean/n:.1f}% | "
              f"{100*after/n:.1f}% | {100*flips/n:.1f}% | {good_good} | "
              f"{good_bad} | {bad_good} | {bad_bad} | "
              f"[{100*lo:.1f}, {100*hi:.1f}] percentage points")


if __name__ == "__main__":
    main()
