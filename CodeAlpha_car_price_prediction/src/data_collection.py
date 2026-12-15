"""Dataset loader for the CarDekho vehicle pricing dataset (`car data.csv`)."""

from pathlib import Path
import pandas as pd


DEFAULT_DATASET_PATH = Path(__file__).resolve().parent.parent / "car data.csv"


def load_car_dataset(dataset_path: str | Path | None = None) -> pd.DataFrame:
    """Load the raw vehicle pricing dataset from CSV."""
    path = Path(dataset_path) if dataset_path is not None else DEFAULT_DATASET_PATH
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")
    return pd.read_csv(path)


if __name__ == "__main__":
    df = load_car_dataset()
    print(f"Loaded car data.csv with shape {df.shape}")
    print(df.head(5).to_string(index=False))
