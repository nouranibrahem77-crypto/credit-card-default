from pathlib import Path

import pandas as pd


def load_dataset(file_path: Path) -> pd.DataFrame:
    """
    Load a CSV dataset from the given file path.

    Args:
        file_path: Path to the CSV file.

    Returns:
        A pandas DataFrame containing the loaded data.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the dataset is empty.
    """

    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    dataframe = pd.read_csv(file_path)

    if dataframe.empty:
        raise ValueError("The dataset is empty.")

    return dataframe
