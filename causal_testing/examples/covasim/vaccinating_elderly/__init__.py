"""
Set up the Covasim vaccinating elderly causal testing objects for easy import.
"""

from importlib import resources

import pandas as pd

from causal_testing.specification.causal_dag import CausalDAG

ROOT = "causal_testing.examples.covasim.vaccinating_elderly"

# Pre-recorded data: 30 runs of Covasim (v3.0.7) with the default Pfizer vaccine (vaccine = 0) and 30 runs with the
# same vaccine prioritised for the elderly (vaccine = 1).
data_path = resources.files(ROOT).joinpath("simulated_data.csv")
dag_path = resources.files(ROOT).joinpath("dag.dot")

dag = CausalDAG(dag_path)
df = pd.read_csv(data_path)
