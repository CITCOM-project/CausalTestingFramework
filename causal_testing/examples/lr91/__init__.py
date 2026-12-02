"""
Set up the Luo-Rudy causal testing objects for easy import.
"""

from importlib import resources

import pandas as pd

from causal_testing.specification.causal_dag import CausalDAG

ROOT = "causal_testing.examples.lr91"

data_path = resources.files(ROOT).joinpath("normalised_results.csv")
raw_data_path = resources.files(ROOT).joinpath("results.csv")
dag_path = resources.files(ROOT).joinpath("dag.dot")

# The six maximum conductance inputs varied in the sensitivity analysis.
conductances = ["G_Na", "G_si", "G_K", "G_K1", "G_Kp", "G_b"]

# The uniform design distribution for each conductance, i.e. the (min, max) range it was sampled from
# (Chang et al. 2015, as given in Section 5.2.4 of the paper).
design_distributions = {
    "G_Na": (17.250, 28.750),
    "G_si": (0.0675, 0.1125),
    "G_K": (0.2115, 0.3525),
    "G_K1": (0.4535, 0.7559),
    "G_Kp": (0.0137, 0.0229),
    "G_b": (0.0294, 0.0490),
}

dag = CausalDAG(dag_path)
df = pd.read_csv(data_path)
raw_df = pd.read_csv(raw_data_path, index_col=0)
