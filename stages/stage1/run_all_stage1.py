from pathlib import Path

import pandas as pd

from stages.stage1.fit_stage1 import main


SCENARIOS = [
    "shared_effects",
    "ancestry_dependent",
    "locus_varying",
    "nonlinear_link"
]

N_REPLICATES = 10


def run_all():

    for scenario in SCENARIOS:

        scenario_dir = Path("data") / scenario
        output_dir = Path("outputs/stage1") / scenario

        matrices = []

        for replicate in range(N_REPLICATES):

            print(f"Running {scenario}, replicate {replicate}")

            out = output_dir / f"replicate_{replicate}"

            # Fit models and export all three files
            main(str(scenario_dir), replicate, out)

            # Collect transfer matrices
            matrix = pd.read_csv(
                out / "transfer_matrix.csv",
                index_col=0
            )

            matrices.append(matrix)

        # Combine all ten replicates
        combined = pd.concat(matrices)

        grouped = combined.groupby(level=0, sort=False)

        # Calculate mean and standard error
        mean_matrix = grouped.mean()
        se_matrix = grouped.sem()

        mean_matrix.to_csv(
            output_dir / "transfer_mean.csv"
        )

        se_matrix.to_csv(
            output_dir / "transfer_se.csv"
        )

        print(f"Completed {scenario}")


if __name__ == "__main__":
    run_all()
