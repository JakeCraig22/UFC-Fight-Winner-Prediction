"""Rebuild the CSVs and tree diagram used in the UFC analysis."""

import subprocess
import sys
from pathlib import Path

scripts = [
    "clean_ufc.py",
    "build_features.py",
    "split_data.py",
    "train_models.py",
    "train_final_model.py",
]

if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    for script in scripts:
        print("Running", script, flush=True)
        subprocess.run([sys.executable, script], cwd=folder, check=True)
