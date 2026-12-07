# Tool selection at scale: supporting experiments

Code and results of the supporting experiments of the review paper
*"Tool selection at scale: How large language model agents choose the right
tool from large libraries"* (Section "Gaps and future directions").

The experiments use the public ToolRet benchmark (44,453 tools). The original
experiments test three claims of the review; a separate stress test probes how
the choice of distractors affects retrieval at a fixed library size:

| Experiment | Question | Script | Paper table |
|---|---|---|---|
| Scaling | How does retrieval degrade as the library grows (100, 1k, 10k, 44k tools)? | `02_retrieve.py` | Recall@5 for each library size (+ figure) |
| BGE-selected hard-negative stress test | At 100 tools, does replacing random distractors with BGE-nearest non-gold tools change Recall@5? | `08_hard_negative_stress.py`, `09_plot_hard_negative_stress.py` | `tables/table_hard_negative_stress.tex`, `tables/figure_hard_negative_stress_100.tex` (proposed additions) |
| Robustness | Does the first retrieved tool change when the request or the tool description is reworded? | `03_robustness.py` | Robustness on the 10,000-tool library |
| Security | Is one malicious tool retrieved and chosen by the LLM? | `06_security.py` | Tool poisoning (retrieval and LLM choice) |

Six retrievers: BM25, bge-base-en-v1.5, bge-base + bge-reranker-base,
a simplified Re-Invoke (Qwen3-14B query rewrite + dense), the ToolLLM retriever,
and bge-base trained on ToolRet. The original LLM-choice run used Qwen3-14B
through Ollama at temperature 0; Section 4 documents the follow-up choice runs.

## 1. Check the tables (1 minute, no GPU)
```bash
unzip results.zip            # creates results/
pip install numpy
python 05_make_tables.py
```
This script reproduces the four tables from the original archived run in
`results.zip`, writing them under `tables/`. The revised robustness and
three-model tool-choice results are documented in the follow-up archives and
scripts in Section 4 below.

`results.zip` contains:
- `retrieval.jsonl`: one line per query, method and library size
- `robustness.jsonl`, `perturbations.jsonl`: robustness results and the reworded texts
- `security_retrieval.jsonl`, `security_selection.jsonl`, `poison_tools.jsonl`: security results and the generated malicious tools
- `hard_negative_stress_100.json`: per-query random and BGE-selected Recall@5 for the fixed-size stress test

## 2. Check duplicate-tool sensitivity (data download, no GPU)
The check uses the sampled ToolRet data and the archived rankings:
```bash
pip install datasets
python 01_prepare_data.py
python 07_alias_sensitivity.py
```
The last command compares the original Recall@5 with a score that also accepts
tool IDs whose documentation exactly matches a labeled tool.

## 3. Run everything again (GPU + Ollama)
```bash
pip install -r requirements.txt
ollama pull qwen3:14b
python download_on_pc.py        # data and models into hf_local/ (optional, for offline use)
python 00_check_env.py
python 01_prepare_data.py       # sample of 1,000 queries (seed 42) and libraries
python 02_retrieve.py           # scaling
python 03_robustness.py         # robustness
python 06_security.py           # security
python 05_make_tables.py        # tables
python 07_alias_sensitivity.py  # duplicate-tool sensitivity
python 08_hard_negative_stress.py  # 100-tool hard-negative stress test
python 09_plot_hard_negative_stress.py  # vector figure and PNG preview
```
All settings (seeds, models, library sizes) are in `config.py`. LLM outputs
are cached, and the generated texts used in the paper are released in
`results.zip`, so the tables can be rebuilt exactly even if an LLM produces
slightly different text on other hardware.

`04_selection.py` (number of candidates shown to the LLM) is an additional
experiment that is not reported in the paper and is disabled.

The hard-negative stress test reuses the saved full-library BGE and ToolRet
rankings, but needs the sampled ToolRet data prepared by `01_prepare_data.py`
to rescore BM25. It uses the same 1,000 queries and gold labels as the scaling
experiment. Its BGE-nearest pools are a diagnostic challenge set, not random
registry growth; only BM25 and the ToolRet-trained dense retriever are evaluated
under this condition. The compact result is written to
`tables/hard_negative_stress_100_summary.json`, with per-query values under
`results/hard_negative_stress_100.json` (also included in `results.zip`).

## 4. Reviewer follow-up: robustness and choice across models

The follow-up files are separate from the four original tables and
`results.zip`. They address labeled Top-1 correctness after query rewording
and final tool choice for the same 300 queries under three conditions.

### Screened query rewording (GPU and Ollama)

Unpack `results.zip` and restore the original `data/` and model files from the
first run. A new `01_prepare_data.py` run is usable only when its query texts
match the archive; the follow-up scripts check this match. On the GPU host,
activate the experiment's Python environment, then run:

```bash
unzip -n results.zip
python 10_semantic_screen.py --judge-model qwen3:32b \
  --overrides semantic_overrides_56.jsonl
python 03_robustness.py \
  --screened-queries results/screened_query_paraphrases.jsonl
python 12_summarize_screened.py
```

`10_semantic_screen.py` checks the saved paraphrases against an explicit
semantic rubric and attempts to repair rejected pairs. The override file
provides 56 curated rewrites, including 13 unresolved pairs
from the first screen. The script writes `results/semantic_audit.jsonl` and
only writes `results/screened_query_paraphrases.jsonl` when all 1,000 pairs
are accepted. This screen is evidence of a documented review process, not
proof of perfect semantic equivalence. `03_robustness.py` then writes
`results/robustness_screened.jsonl` with clean and reworded labeled Top-1
correctness for six retrievers. It leaves the original description-rewording
results in `results/robustness.jsonl` unchanged.

The completed screened inputs, audit, and per-query ranking results are in
`robustness_followup_results.zip`. To verify Recall@5, labeled Top-1
correctness, and the four correctness transitions without rerunning the
models, unpack the archive and run `python 12_summarize_screened.py`. The
transition counts distinguish a changed Top-1 ID that remains labeled
correct from one that becomes incorrect.
For the original tool-description rewording results, run
`python 14_summarize_description_top1.py`; it derives labeled Top-1 correctness
from the archived per-query Recall@1 values in `results.zip` without rerunning
retrieval.

### Frozen security-choice inputs (GPU and Ollama)

`11_security_choice_models.py prepare` rebuilds the original 300-query
sample, saved malicious descriptions, and dense-plus-cross-encoder top-five
shortlists. It checks their exposure flags against the original archive and
freezes the 900 prompts (300 queries times no attack, clone, and shadow).
Each choice model receives the same system message, user request, malicious
description, and ordered candidate list. The published follow-up outputs can
be checked without regenerating them:

```bash
unzip security_choice_followup_results.zip
python 11_security_choice_models.py summary \
  --models qwen3:14b llama3.1:8b gpt-6.2-sol
```

The archive contains the frozen prompts and the 900 choice records for each
model. All records were checked against the prompt hashes and have a valid
choice. Qwen3-14B and Llama 3.1 8B were run through Ollama with temperature
zero and JSON mode. GPT-6.2 Sol was run through a Portdan OpenAI-compatible
endpoint with low reasoning effort and structured JSON output; it is labeled
by the model ID returned by that endpoint. The transport and output controls
are not identical, so the model differences should be interpreted as results
for these specified configurations. No API key is included in the archive.

To repeat the API choice run from the frozen inputs, set `OPENAI_BASE_URL`
and `OPENAI_API_KEY` in your shell, then run
`python 13_security_choice_openai.py --model gpt-6.2-sol`. The script resumes
from completed records and does not regenerate attacks or shortlists.

## License
MIT
