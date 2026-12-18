import os

# Set before src.config is imported: tests read data/sample.
os.environ["DATA_SOURCE"] = "sample"
