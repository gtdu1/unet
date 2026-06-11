from pathlib import Path
import sys

from search_transolver_diff_react import main


ROOT = Path(__file__).resolve().parent


if __name__ == "__main__":
    main(
        default_search_config=ROOT / "configs" / "shallow_water" / "wdno_search.yaml",
        default_output_dir="outputs/wdno_shallow_water_search",
        description="Grid search WDNO hyperparameters on shallow_water.",
        argv=["--train_script", "train3.py", *sys.argv[1:]],
    )
