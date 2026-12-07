"""Step 5: aggregate results into LaTeX tables and PDF figures.

All numbers are means over queries with 95% bootstrap confidence
intervals (resampling queries). For library sizes with several distractor
seeds, each query's score is first averaged over seeds.
"""
import os
from collections import defaultdict

import config as C
from common import bootstrap_ci, read_jsonl

NAMES = {"bm25": "BM25", "dense": "Dense (bi-encoder)",
         "dense_rerank": "Dense + cross-encoder", "llm_rewrite": "LLM rewrite + dense"}
ORDER = ["bm25", "dense", "dense_rerank", "llm_rewrite"]


def fmt(mean, lo, hi, pct=True):
    f = 100 if pct else 1
    return f"{mean*f:.1f} {{\\scriptsize [{lo*f:.1f}, {hi*f:.1f}]}}"


def size_of(pool):
    return pool.split("_s")[0]


def save(name, text):
    path = os.path.join(C.TABLES_DIR, name)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print("wrote", path)


def table_e1(rows):
    metrics = [f"recall@{k}" for k in C.TOP_KS] + [f"ndcg@{C.NDCG_K}", "mrr"]
    full = [r for r in rows if r["pool"] == "full_s0"]
    methods = [m for m in ORDER if any(r["method"] == m for r in full)]
    label = lambda x: x.replace("recall", "R").replace("ndcg", "NDCG").upper() \
        if x != "mrr" else "MRR"  # noqa: E731
    head = " & ".join(["Method"] + [label(m) for m in metrics]
                      + ["Median latency (ms)"])
    lines = ["\\begin{tabular}{l" + "c" * (len(metrics) + 1) + "}", "\\toprule",
             head + " \\\\", "\\midrule"]
    for m in methods:
        rs = [r for r in full if r["method"] == m]
        cells = [fmt(*bootstrap_ci([r[x] for r in rs])) for x in metrics]
        lat = sorted(r["latency_ms"] for r in rs)
        cells.append(f"{lat[len(lat)//2]:.0f}")
        lines.append(" & ".join([NAMES[m]] + cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    save("table_e1_methods.tex", "\n".join(lines) + "\n")


def per_query_over_seeds(rows, metric):
    """{(method, size): {qid: mean over seeds}}"""
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        acc[(r["method"], size_of(r["pool"]))][r["qid"]].append(r[metric])
    return {k: {q: sum(v) / len(v) for q, v in d.items()} for k, d in acc.items()}


def table_and_fig_e2(rows, metric="recall@5"):
    agg = per_query_over_seeds(rows, metric)
    sizes = [str(s) for s in C.POOL_SIZES]
    methods = [m for m in ORDER if any(k[0] == m for k in agg)]
    lines = ["\\begin{tabular}{l" + "c" * len(sizes) + "}", "\\toprule",
             " & ".join(["Method"] + [f"$N={s}$" if s != "full" else "Full"
                                      for s in sizes]) + " \\\\", "\\midrule"]
    curves = {}
    for m in methods:
        cells, ys = [], []
        for s in sizes:
            vals = list(agg.get((m, s), {}).values())
            mean, lo, hi = bootstrap_ci(vals)
            cells.append(fmt(mean, lo, hi))
            ys.append((mean, lo, hi))
        curves[m] = ys
        lines.append(" & ".join([NAMES[m]] + cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    save(f"table_e2_scaling_{metric.replace('@', '')}.tex", "\n".join(lines) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n_full = len(read_jsonl(os.path.join(C.DATA_DIR, "tools.jsonl")))
    xs = [int(s) if s != "full" else n_full for s in sizes]
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for m, ys in curves.items():
        ax.plot(xs, [100 * y[0] for y in ys], marker="o", label=NAMES[m])
        ax.fill_between(xs, [100 * y[1] for y in ys], [100 * y[2] for y in ys],
                        alpha=0.15)
    ax.set_xscale("log")
    ax.set_xlabel("Tool library size (log scale)")
    ax.set_ylabel(metric.replace("recall", "Recall") + " (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    path = os.path.join(C.TABLES_DIR, f"fig_e2_scaling_{metric.replace('@', '')}.pdf")
    fig.savefig(path)
    print("wrote", path)


def table_e3(rows):
    rows = [r for r in rows if r.get("pert_ok", 1)]   # drop failed perturbations
    conds = [("query_paraphrase", "Query paraphrase"),
             ("desc_rewrite", "Description rewrite")]
    lines = ["\\begin{tabular}{llccc}", "\\toprule",
             "Perturbation & Method & R@5 clean & $\\Delta$R@5 & Top-1 flip (\\%) \\\\",
             "\\midrule"]
    for c, cname in conds:
        for m in ORDER:
            rs = [r for r in rows if r["method"] == m and r["condition"] == c]
            if not rs:
                continue
            clean = bootstrap_ci([r["clean_recall@5"] for r in rs])
            delta = bootstrap_ci([r["pert_recall@5"] - r["clean_recall@5"] for r in rs])
            flip = bootstrap_ci([r["top1_flip"] for r in rs])
            lines.append(f"{cname} & {NAMES[m]} & {fmt(*clean)} & "
                         f"{fmt(*delta)} & {fmt(*flip)} \\\\")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    save("table_e3_robustness.tex", "\n".join(lines) + "\n")


def table_and_fig_e4(rows):
    models = sorted({r["model"] for r in rows})
    lines = ["\\begin{tabular}{lccccc}", "\\toprule",
             "Model & $k$ & Gold in top-$k$ & Selection acc. & Acc. $\\mid$ gold in list & Prompt tokens \\\\",
             "\\midrule"]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for mo in models:
        ys = []
        for k in C.SELECTION_KS:
            rs = [r for r in rows if r["model"] == mo and r["k"] == k]
            hit = bootstrap_ci([r["hit"] for r in rs])
            acc = bootstrap_ci([r["correct"] for r in rs])
            cond = bootstrap_ci([r["correct"] for r in rs if r["hit"]])
            tok = sum(r["prompt_tokens"] for r in rs) / len(rs)
            lines.append(f"{mo} & {k} & {fmt(*hit)} & {fmt(*acc)} & "
                         f"{fmt(*cond)} & {tok:.0f} \\\\")
            ys.append(acc)
        lines.append("\\midrule")
        ax.plot(C.SELECTION_KS, [100 * y[0] for y in ys], marker="o", label=mo)
        ax.fill_between(C.SELECTION_KS, [100 * y[1] for y in ys],
                        [100 * y[2] for y in ys], alpha=0.15)
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    save("table_e4_selection.tex", "\n".join(lines) + "\n")
    ax.set_xlabel("Candidates shown to the LLM ($k$)")
    ax.set_ylabel("Selection accuracy (%)")
    ax.set_xticks(C.SELECTION_KS)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    path = os.path.join(C.TABLES_DIR, "fig_e4_selection.pdf")
    fig.savefig(path)
    print("wrote", path)


def main():
    os.makedirs(C.TABLES_DIR, exist_ok=True)
    p = lambda n: os.path.join(C.RESULTS_DIR, n)  # noqa: E731
    if os.path.exists(p("retrieval.jsonl")):
        rows = read_jsonl(p("retrieval.jsonl"))
        table_e1(rows)
        table_and_fig_e2(rows, "recall@5")
        table_and_fig_e2(rows, f"ndcg@{C.NDCG_K}")
    if os.path.exists(p("robustness.jsonl")):
        table_e3(read_jsonl(p("robustness.jsonl")))
    if os.path.exists(p("selection.jsonl")):
        table_and_fig_e4(read_jsonl(p("selection.jsonl")))


if __name__ == "__main__":
    main()
