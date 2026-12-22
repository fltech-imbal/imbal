"""PyCharm Run: regenerate only the figures using the existing imbal plotter."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(DIRECTORY.parent))

import pandas as pd
from analysis_reports import plot_predictions
from run_analysis import package_outputs


def main():
    for dataset in ("sep_c", "sep_e"):
        path = DIRECTORY / f"{dataset}_best_model_predictions.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Run run_analysis.py first: {path}")
        plot_predictions(dataset, pd.read_csv(path))
    package_outputs()


if __name__ == "__main__":
    main()
