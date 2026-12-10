
# Credit Card Default Prediction

Machine Learning project for predicting
credit card payment default.

## Requirements

- Python 3.12
- uv

## Installation

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
cd credit-card-default
```

Install dependencies:

```bash
uv sync --python 3.12
```

## Run the Notebook

```bash
uv run jupyter lab
```

Open:

`notebooks/data_inspection.ipynb`

## Run Tests

```bash
uv run pytest -v
```

## Code Quality

```bash
uv run ruff check .
```

## Dataset

UCI Credit Card Default Dataset.

## Project Structure

- `data/`: Dataset files.
- `notebooks/`: Jupyter notebooks.
- `src/`: Python source code.
- `tests/`: Unit tests.
- `figures/`: Generated figures.
- `reports/`: Project reports.
