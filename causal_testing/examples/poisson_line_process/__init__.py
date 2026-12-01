"""
Set up the Poisson line process causal testing objects for easy import.
"""

from importlib import resources

import pandas as pd

from causal_testing.specification.causal_dag import CausalDAG

ROOT = "causal_testing.examples.poisson_line_process"

random_data_path = resources.files(ROOT).joinpath("random_data.csv")
smt_data_path = resources.files(ROOT).joinpath("smt_data.csv")
dag_path = resources.files(ROOT).joinpath("dag.dot")
tests_path = resources.files(ROOT).joinpath("causal_tests.json")
completed_tests_path = resources.files(ROOT).joinpath("causal_test_results.json")

dag = CausalDAG(dag_path)
random_df = pd.read_csv(random_data_path)
smt_df = pd.read_csv(smt_data_path)

smt_df.astype(float).to_csv(smt_data_path)
