#!/bin/bash
# Runs the whole project from scratch:  bash run.sh
# Safe to run again: finished steps (install, index) are reused.
set -e                      # stop at the first error
cd "$(dirname "$0")"        # work from this script's folder

if [ ! -d .venv ]; then
  echo "== Creating a private Python environment (.venv) =="
  python3 -m venv .venv
fi
source .venv/bin/activate

echo "== Installing libraries (first time takes a few minutes) =="
pip install --quiet --upgrade pip
pip install --quiet -r requirements.txt

echo "== Running tests =="
python -m pytest -q

if [ ! -f data/index.faiss ]; then
  echo "== Step 1: download dataset and build the vector index =="
  python build_index.py
fi

echo "== Step 2: evaluate the five retrieval systems =="
python evaluate.py

echo "== Step 3: rerank depth experiment =="
python sweep.py

if [ -n "$ANTHROPIC_API_KEY" ]; then
  echo "== Step 4: grade generated answers =="
  python evaluate_answers.py
else
  echo "== Skipping answer grading: ANTHROPIC_API_KEY is not set =="
fi

echo
echo "Done. Reports are in the results/ folder."
