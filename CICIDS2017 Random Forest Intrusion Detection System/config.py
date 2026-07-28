import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent


def get_base_dir():
    """Return base directory for the project.

    Priority: environment variable `CICIDS_BASE_DIR`, otherwise the module directory.
    """
    env = os.getenv("CICIDS_BASE_DIR")
    return Path(env) if env else PROJECT_ROOT


def get_paths(base_dir: str | Path | None = None) -> dict:
    """Return a dict of Path objects for all important files and folders.

    Optional `base_dir` overrides the environment/default base directory.
    Individual paths may be overridden with environment variables:
    - `CICIDS_DATA` (filename for dataset)
    - `CICIDS_MODEL_DIR`, `CICIDS_OUTPUT_DIR`, `CICIDS_MODEL_FILE`
    """
    base = Path(base_dir) if base_dir else get_base_dir()

    data_fname = os.getenv("CICIDS_DATA", "cleaned_cicids2017_binary_subset.csv")
    model_dir = os.getenv("CICIDS_MODEL_DIR", "models")
    output_dir = os.getenv("CICIDS_OUTPUT_DIR", "outputs")
    model_file = os.getenv("CICIDS_MODEL_FILE", "random_forest_cicids.pkl")
    handoff_model_file = os.getenv("CICIDS_HANDOFF_MODEL_FILE", "random_forest_model.pkl")

    model_dir_path = base / model_dir
    output_dir_path = base / output_dir

    paths = {
        "BASE_DIR": base,
        "DATA_PATH": base / data_fname,
        "MODEL_DIR": model_dir_path,
        "MODEL_PATH": model_dir_path / model_file,
        "MODEL_HANDOFF_PATH": model_dir_path / handoff_model_file,
        "OUTPUT_DIR": output_dir_path,
        "PREDICTIONS_PATH": output_dir_path / "test_predictions.csv",
        "METRICS_PATH": output_dir_path / "metrics_random_forest.json",
        "METRICS_CSV_PATH": output_dir_path / "metrics.csv",
        "CONFUSION_MATRIX_PATH": output_dir_path / "confusion_matrix.png",
        "ROC_CURVE_PATH": output_dir_path / "roc_curve.png",
        "FEATURE_IMPORTANCE_PATH": output_dir_path / "feature_importance.png",
    }

    return paths
