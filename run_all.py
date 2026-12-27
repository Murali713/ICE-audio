"""All result tables and result figures of the paper from the saved scores of every clip (results/), a few minutes.

    python run_all.py
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
STEPS = [
    "report.py --work saved_run --out results",
    "all_grids.py --work saved_run --out results",
    "ablation.py --work saved_run --homes saved_run/homes --out results --saved",
    "sensitivity.py --work saved_run --out results --saved",
    "homes_report.py --homes saved_run/homes --set test --out results",
    "homes_report.py --homes saved_run/homes --set test2 --out results",
    "homes_report.py --homes saved_run/homes --set test3 --out results",
    "figures/results.py --work saved_run --out results/paper",
    "figures/text_numbers.py --work saved_run --out results/paper",
    "figures/homes.py --homes saved_run/homes --test saved_run/test.csv.gz --out results/paper",
    "figures/confidence.py --work saved_run --homes saved_run/homes --out results/paper",
]
os.chdir(ROOT)
os.makedirs("results/paper/figures", exist_ok=True)
env = {**os.environ, "PYTHONPATH": ROOT}
for s in STEPS:
    print("\n>>", s, flush=True)
    subprocess.run([sys.executable, *s.split()], check=True, env=env)
