#!/usr/bin/env bash
# Run from the original experiment directory on the GPU server.
set -euo pipefail

second_model="${1:-qwen3:32b}"
run_mode="${2:-all}"
if [[ -z "${PYTHON_BIN:-}" ]]; then
  if command -v python >/dev/null 2>&1; then
    PYTHON_BIN=python
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN=python3
  else
    echo "Neither python nor python3 is available; activate the experiment environment" >&2
    exit 2
  fi
fi
echo "Python executable: $(command -v "$PYTHON_BIN")"
if [[ "$second_model" == "qwen3:14b" ]]; then
  echo "Choose a second model different from qwen3:14b" >&2
  exit 2
fi
if [[ "$run_mode" != "all" && "$run_mode" != "prepare-only" ]]; then
  echo "Usage: bash run_reviewer_followup_hpc.sh JUDGE_MODEL [all|prepare-only]" >&2
  exit 2
fi

for file in data/queries_sample.jsonl data/tools.jsonl data/pools.json results.zip; do
  if [[ ! -f "$file" ]]; then
    echo "Missing $file. Use the original prepared data from the first run." >&2
    exit 2
  fi
done

unzip -n results.zip
for file in results/perturbations.jsonl results/poison_tools.jsonl \
            results/security_selection.jsonl; do
  if [[ ! -f "$file" ]]; then
    echo "Missing archived input $file" >&2
    exit 2
  fi
done
"$PYTHON_BIN" - <<'PY'
from pathlib import Path
from zipfile import ZipFile

names = ("results/perturbations.jsonl", "results/poison_tools.jsonl",
         "results/security_selection.jsonl")
with ZipFile("results.zip") as archive:
    for name in names:
        if Path(name).read_bytes() != archive.read(name):
            raise SystemExit(f"{name} differs from results.zip; restore or "
                             "relocate the existing file before proceeding")
print("Archived input files match results.zip")
PY

echo "[1/5] Checking HPC environment and archived inputs"
"$PYTHON_BIN" 00_check_env.py
"$PYTHON_BIN" -c 'import numpy, torch, sentence_transformers; assert torch.cuda.is_available(), "CUDA GPU unavailable"'

# Complete the 1,000-pair operational semantic screen before any re-ranking.
echo "[2/5] Screening 1,000 query paraphrases"
screen_args=(--judge-model "$second_model")
if [[ -n "${SEMANTIC_OVERRIDES:-}" ]]; then
  screen_args+=(--overrides "$SEMANTIC_OVERRIDES")
fi
"$PYTHON_BIN" 10_semantic_screen.py "${screen_args[@]}"
echo "[3/5] Recomputing six retrieval methods on the screened pairs"
"$PYTHON_BIN" 03_robustness.py \
  --screened-queries results/screened_query_paraphrases.jsonl
"$PYTHON_BIN" 12_summarize_screened.py

# Freeze 300 x 3 identical choice prompts, then evaluate both models.
echo "[4/5] Freezing 900 security choice prompts"
"$PYTHON_BIN" 11_security_choice_models.py prepare
echo "[5/5] Running the Qwen3-14B choice baseline"
"$PYTHON_BIN" 11_security_choice_models.py run --models qwen3:14b
"$PYTHON_BIN" 11_security_choice_models.py summary --models qwen3:14b

if [[ "$run_mode" == "prepare-only" ]]; then
  "$PYTHON_BIN" - <<'PY'
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

home = Path.home()
with ZipFile(home / "choice_inputs_for_pc.zip", "w", ZIP_DEFLATED) as archive:
    for name in ("security_choice_prompts.jsonl",
                 "security_choice_qwen3_14b.jsonl"):
        archive.write(Path("results") / name, name)
print("PC choice inputs:", home / "choice_inputs_for_pc.zip")
PY
else
  echo "Running the second choice model on the HPC"
  "$PYTHON_BIN" 11_security_choice_models.py run --models "$second_model"
  "$PYTHON_BIN" 11_security_choice_models.py summary --models qwen3:14b "$second_model"
fi
