"""Run the whole pipeline.

python main.py                  full data in data/raw
python main.py --sample         small sample, writes to outputs/sample
python main.py --extract        refresh the interactions from SQL Server first
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def run(title: str, module: str, *arguments: str, env: dict) -> None:
    print(f"\n=== {title}", flush=True)
    subprocess.run([sys.executable, "-m", module, *arguments], cwd=PROJECT_ROOT, env=env, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--sample", action="store_true", help="use data/sample and a short training")
    source.add_argument("--extract", action="store_true", help="read the interactions from SQL Server first")
    args = parser.parse_args()

    env = {
        **os.environ,
        "DATA_SOURCE": "sample" if args.sample else "full",
        "PYTHONIOENCODING": "utf-8",
        "MPLBACKEND": "Agg",
        "TF_CPP_MIN_LOG_LEVEL": "3",
    }
    steps = [
        ("Preprocess interactions", "src.data.preprocess_interacciones"),
        ("Preprocess customers (B2C)", "src.data.preprocess_clientes"),
        ("Preprocess resellers (B2B)", "src.data.preprocess_resellers"),
        ("Preprocess products", "src.data.preprocess_productos"),
        ("t-SNE projections", "src.visualization.visualizador_tsne"),
        ("Train and evaluate the networks", "src.models.train_models",
         *(("--folds", "3", "--epochs", "10") if args.sample else ())),
        ("Evaluation figures", "src.visualization.model_report"),
    ]
    if args.extract:
        steps.insert(0, ("Extract interactions from SQL Server", "src.data.extract_interacciones"))

    try:
        for title, module, *arguments in steps:
            run(title, module, *arguments, env=env)
    except subprocess.CalledProcessError as error:
        sys.exit(f"\nPipeline stopped: {title} failed with exit code {error.returncode}")
    print("\nPipeline finished.")


if __name__ == "__main__":
    main()
