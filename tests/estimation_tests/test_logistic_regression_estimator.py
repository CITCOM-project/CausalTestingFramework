"""
This module tests the logistic regression estimator against the scarf example from
https://investigate.ai/regression/logistic-regression/.
"""

import numpy as np
import pytest

from causal_testing.estimation.logistic_regression_estimator import LogisticRegressionEstimator


def test_odds_ratio(scarf_df):
    """
    Test that the unit odds ratio matches the scarf example.
    """
    logistic_regression_estimator = LogisticRegressionEstimator(
        treatment_variable="length_in",
        outcome_variable="completed",
        control_value=65,
        treatment_value=55,
        adjustment_set=set(),
    )
    effect_estimate = logistic_regression_estimator.estimate_unit_odds_ratio(scarf_df)
    assert round(effect_estimate.effect_estimate.iloc[0], 4) == 0.8948


def test_rank_deficient_design_matrix_raises(scarf_df):
    """
    Test that a rank-deficient design matrix (here, a constant adjustment variable that is collinear with the
    intercept) raises a LinAlgError deterministically, rather than depending on LAPACK flagging the Hessian as singular.
    """
    estimator = LogisticRegressionEstimator(
        treatment_variable="length_in",
        outcome_variable="completed",
        control_value=65,
        treatment_value=55,
        adjustment_set={"large_gauge"},
    )
    with pytest.raises(np.linalg.LinAlgError, match="Rank-deficient design matrix"):
        estimator.fit_model(scarf_df.assign(large_gauge=1))
