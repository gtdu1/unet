from pathlib import Path

from search_transolver_diff_react import main


ROOT = Path(__file__).resolve().parent


if __name__ == "__main__":
    main(
        default_search_config=ROOT / "configs" / "shallow_water" / "transolver_search.yaml",
        default_output_dir="outputs/transolver_shallow_water_search",
        description="Grid search Transolver hyperparameters on shallow_water.",
    )
