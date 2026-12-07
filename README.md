# Controlled evaluation of tool-retrieval families on ToolRet

Code for the empirical section of *Tool selection at scale: How large language
model agents choose the right tool from large libraries*. It instantiates the
evaluation protocol proposed in the review on the ToolRet benchmark
(Shi et al., Findings of ACL 2025).

## Experiments

| ID | Question | Script |
|----|----------|--------|
| E1 | How do retrieval families compare under identical conditions? | `02_retrieve.py` |
| E2 | How does accuracy degrade as the tool library grows (100 / 1k / 10k / full)? | `02_retrieve.py` |
| E3 | How stable is each family under meaning-preserving rewording of queries and of tool documentation? | `03_robustness.py` |
| E4 | Does showing the LLM fewer retrieved candidates (k = 1…20) help it select the right tool? | `04_selection.py` |

Retrieval families: BM25 (lexical), dense bi-encoder, dense + cross-encoder
reranking, and LLM query rewriting + dense retrieval. Every setting
(models, sample size, seeds, library sizes) is in `config.py`.

## How to run (on the GPU server)

```bash
# 1. environment
python -m venv .venv && source .venv/bin/activate
pip install -i https://mirrors.aliyun.com/pypi/simple -r requirements.txt
# LLMs used: qwen3:14b and qwen3:32b via Ollama (ollama pull qwen3:14b qwen3:32b)
# No Hugging Face access on the server: run download_on_pc.py on a PC,
# then copy the resulting hf_local/ folder next to config.py (offline mode)

# 2. check GPU, packages, Ollama, Hugging Face access
python 00_check_env.py

# 3. run (each step caches its work; an interrupted run resumes)
python 01_prepare_data.py      # minutes
python 02_retrieve.py          # E1 + E2
python 03_robustness.py        # E3 (calls the LLM ~2-3k times)
python 04_selection.py         # E4 (calls the LLM ~3k times)
python 05_make_tables.py       # LaTeX tables + PDF figures in tables/
```

Use `nohup python 02_retrieve.py > logs_02.txt 2>&1 &` so a run survives an
SSH disconnect.

## Outputs

- `data/data_stats.json` — counts for the setup section of the paper.
- `results/*.jsonl` — one row per query, method and condition (raw results).
- `results/perturbations.jsonl` — every paraphrase and rewritten description.
- `tables/*.tex`, `tables/*.pdf` — tables and figures for the paper.

All reported numbers are means over queries with 95% bootstrap confidence
intervals (1,000 resamples). For library sizes below the full corpus, each
query's score is first averaged over three distractor-sampling seeds.
LLM calls use temperature 0 and a fixed seed.
