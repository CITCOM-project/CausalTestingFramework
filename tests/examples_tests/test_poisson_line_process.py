"""
This module tests the Poisson line process example resources.
"""

import networkx as nx
import pandas as pd

from causal_testing.causal_testing_framework import CausalTestingFramework
from causal_testing.examples import poisson_line_process as plp
from causal_testing.examples.poisson_line_process.poisson_line_process import run
from causal_testing.specification.causal_dag import CausalDAG


def test_load_data():
    """
    Test that the pre-loaded data is equivalent to loading the data path.
    """
    pd.testing.assert_frame_equal(plp.random_df, pd.read_csv(plp.random_data_path))


def test_load_dag():
    """
    Test that the pre-loaded dag is equivalent to loading the dag path.
    """
    assert nx.utils.misc.graphs_equal(plp.dag, CausalDAG(plp.dag_path))


def test_load_tests():
    """
    Test that loading the JSON serialised tests is equivalent to generating them from scratch.
    """
    ctf_load = CausalTestingFramework(dag=plp.dag, df=plp.random_df)
    ctf_load.load_test_cases_from_json(plp.tests_path)

    ctf_generate = CausalTestingFramework(dag=plp.dag, df=plp.random_df)
    ctf_generate.generate_causal_tests()

    pd.testing.assert_frame_equal(ctf_generate.test_dataframe(), ctf_load.test_dataframe())


def test_load_completed_tests():
    """
    Test that loading the JSON serialised tests is equivalent to generating them from scratch.
    """
    ctf_load = CausalTestingFramework(dag=plp.dag, df=plp.random_df)
    ctf_load.load_test_cases_from_json(plp.completed_tests_path)

    ctf_generate = CausalTestingFramework(dag=plp.dag, df=plp.random_df)
    ctf_generate.generate_causal_tests()
    ctf_generate.run_tests(adequacy=True)

    pd.testing.assert_frame_equal(ctf_generate.test_dataframe(), ctf_load.test_dataframe())


def test_plp_run():
    """
    Basic test to check that we can run the PLP and get data out.
    """
    assert run(2.0, 2.0, 1.0, 1) == (8, 15, 2.0, 3.75)


def test_plp_run_zero():
    """
    Basic test to check that we can run the PLP and get data out.
    """
    assert run(2.0, 2.0, 0) == (0, 0, 0, 0)


def test_load_smt_data():
    """
    Test that the SMT data contains 100 runs for each of the 5 intensities in each of the 10 window sizes.
    """
    smt_df = plp.smt_df
    assert len(smt_df) == 5000
    assert (smt_df.groupby(["width", "intensity"]).size() == 100).all()
