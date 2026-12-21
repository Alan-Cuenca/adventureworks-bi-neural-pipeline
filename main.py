"""Validate the data, then train, backtest and draw the figures of every task.

python main.py                  all the data, about an hour on a laptop CPU
python main.py --task cart      one task
python main.py --sample         small sample and short trainings, writes to outputs/sample
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
TASKS = ("repurchase", "stockout", "cart")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample", action="store_true", help="use data/sample/extracts and short trainings")
    parser.add_argument("--task", choices=TASKS, help="run a single task")
    args = parser.parse_args()

    env = {**os.environ, "DATA_SOURCE": "sample" if args.sample else "full", "PYTHONIOENCODING": "utf-8",
           "MPLBACKEND": "Agg", "TF_CPP_MIN_LOG_LEVEL": "3"}
    steps = [("Validate the extracts", ["src.data.validate", *(["--sample"] if args.sample else [])])]
    for task in [args.task] if args.task else TASKS:
        steps += [(f"{task}: backtest and final model", [f"src.pipelines.{task}"]),
                  (f"{task}: figures", [f"src.visualization.{task}_figures"])]
    for title, module in steps:
        print(f"\n=== {title}", flush=True)
        code = subprocess.run([sys.executable, "-m", *module], cwd=PROJECT_ROOT, env=env).returncode
        if code:
            sys.exit(f"\nStopped: {title} failed with exit code {code}")
    print("\nFinished.")


if __name__ == "__main__":
    main()
