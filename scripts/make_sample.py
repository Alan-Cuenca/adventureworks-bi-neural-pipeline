"""Build data/sample from data/raw: python -m scripts.make_sample"""
import pandas as pd

from src.config import FULL_RAW_DIR, SAMPLE_DIR

SEED = 42
ROWS = {"dataset_clientes_final.csv": 600, "dataset_resellers_analisis.csv": 250, "dataset_interacciones.csv": 4000}


def main() -> None:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    for name, rows in ROWS.items():
        frame = pd.read_csv(FULL_RAW_DIR / name, encoding="utf-8").sample(rows, random_state=SEED).sort_index()
        frame.to_csv(SAMPLE_DIR / name, index=False, encoding="utf-8", lineterminator="\n")
    # The whole catalogue (397 products), so every sampled interaction finds its product.
    name = "dataset_productos_inventario.csv"
    pd.read_csv(FULL_RAW_DIR / name, encoding="utf-8").to_csv(
        SAMPLE_DIR / name, index=False, encoding="utf-8", lineterminator="\n"
    )


if __name__ == "__main__":
    main()
