"""
Set up the Covasim disease variants causal testing objects for easy import.
"""

from importlib import resources

import pandas as pd

from causal_testing.specification.causal_dag import CausalDAG

ROOT = "causal_testing.examples.covasim.disease_variants"

# Observational data: 30 runs of Covasim for each of 156 locations (4680 runs in total). Each location was assigned a
# dominant variant at random, and beta was sampled for each run from a normal distribution (sd = 0.002) centred on
# that variant's beta value.
data_path = resources.files(ROOT).joinpath("observational_data.csv")

# Statistical metamorphic testing (SMT) data: 30 runs of Covasim for each of the 156 locations with beta fixed at
# 0.016 (the Beta variant) and again with beta fixed at 0.02672 (the Alpha variant), i.e. 9360 runs in total.
smt_data_path = resources.files(ROOT).joinpath("smt_data.csv")

dag_path = resources.files(ROOT).joinpath("dag.dot")

# The transmissibility (beta) of each COVID-19 variant in Covasim.
variant_betas = {"alpha": 0.02672, "beta": 0.016, "delta": 0.0352, "gamma": 0.0328}

dag = CausalDAG(dag_path)
df = pd.read_csv(data_path)
smt_df = pd.read_csv(smt_data_path)
