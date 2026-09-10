# Build a Recommender System

This project builds a recommender system for user-item preferences using a data science and machine learning workflow. It includes data exploration, feature engineering, model training, evaluation, and recommendation generation in a reusable package structure.

## Project goal

The goal is to create a practical recommendation engine that can:

- learn user-item preference patterns from historical data
- evaluate model performance using meaningful ranking/accuracy metrics
- compare multiple recommendation strategies
- generate recommendations for users based on the best-performing approach

## Repository structure

```text
.
├── README.md
├── pyproject.toml
├── poetry.lock
├── assets/
│   └── project assets and supporting visuals
├── config/
│   ├── matplotlib/
│   └── pandas/
├── data/
│   └── raw or processed project data
├── models/
│   └── trained model artifacts
├── notebooks/
│   └── Build a recommender system.ipynb
├── outputs/
│   └── generated reports, charts, and exports
├── src/
│   └── bars/
│       ├── eda/
│       ├── evaluation/
│       ├── model_selection/
│       ├── modelling/
│       ├── recommenders/
│       ├── utils/
│       ├── __init__.py
│       └── types.py
└── .gitignore
```

## Tech stack

- Python 3.11+
- pandas, NumPy, SciPy
- scikit-learn
- CatBoost and LightGBM
- Surprise
- Matplotlib and Seaborn
- PyYAML
- Jupyter Notebooks
- Poetry for environment and dependency management

## Setup

1. Clone the project repository.
2. Open the project directory.
3. Create and activate a virtual environment with Poetry:

```bash
poetry install
poetry shell
```

4. If you want to run the notebooks directly in Jupyter, install the notebook environment:

```bash
poetry run jupyter notebook
```

## Notebook workflow

The main analysis and modeling workflow is contained in:

- `notebooks/Build a recommender system.ipynb`

This notebook is intended to guide the project from:

- loading and cleaning the data
- exploring rating patterns and user/item distributions
- engineering useful features
- training and comparing recommendation models
- selecting the best-performing approach
- saving outputs and generated recommendations

## Package usage

The reusable logic lives under `src/bars/` and is organized by responsibility, including:

- `eda/` for exploratory analysis utilities
- `evaluation/` for performance metrics and validation logic
- `model_selection/` for comparing candidate models
- `modelling/` for model training and processing functions
- `recommenders/` for recommendation-specific logic
- `utils/` for helper functions and shared tools

## Outputs

The project stores generated artifacts in `outputs/` and trained model results in `models/`. These may include:

- evaluation summaries
- recommendation rankings
- performance charts
- serialized models or predictions

## Notes

- This project follows a modular structure so the code can be reused, tested, and extended.
- Configuration files for plotting and pandas behavior live under `config/`.
- The package is defined in `pyproject.toml` as `bars`, sourced from `src`.

## License

This project is licensed under the MIT License.
