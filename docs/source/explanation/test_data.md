# Test data

A key difference between causal testing and traditional testing is that causal testing operates statistically over *multiple runs* of a system.
This means that the process of collecting test data is completely separate from the process of evaluating test cases.
Furthermore, the process of causal {term}`identification` enables pre-existing data to be used rather than having to collate a bespoke set of system runs without risking untrustworthy test outcomes due to biassed datasets.
The benefit of this is a potentially huge saving in computational cost.

## What does the data look like?

Test data takes the form of a table in which columns represent the variables in your causal DAG and each row represents a run of the system.
The column names should match the names of the nodes in your DAG.
You can include extra columns that are not in the DAG (these will simply be ignored), and you can spread your data across multiple files, which will be concatenated together as long as the column names are consistent.

There is no need to collect this data specially for causal testing.
You can simply collect a set of randomly configured runs of your system, or even use pre-existing data if you have it, for example from previous experiments or sensitivity analyses.
The important thing is that the data records all of the variables that are relevant to the causal relationships you want to test, and that it covers the range of behaviours you are interested in.

## Key assumptions

The causal inference techniques that underpin the Causal Testing Framework make [three key assumptions](https://miguelhernan.org/whatifbook) about the data.
In practice, any test data that records all relevant variables and achieves a good coverage of the input space should satisfy these assumptions.

No unobserved confounding
: This means that all relevant variables have been recorded.
  As discussed in the section on {doc}`causal DAGs <causal_dag>`, it is important to record all relevant causal relationships in the causal DAG to facilitate causal {term}`identification`.
  The Causal Testing Framework provides special estimation techniques that can adjust for unobserved variables in certain circumstances.

% TODO: link to How-to -> Adjusting for unobservable confounding once it exists.

Consistency
: Formally, this means that the observed output of a run of the system under a particular configuration matches the {term}`potential outcome` under that configuration.
  Intuitively, this should be trivially true (especially for software systems) if the causal test case and the causal DAG are both well-specified.
  For example, when examining the relationship between a person's weight and their risk of heart attack, the risk (and thus the potential outcomes) associated with different weight loss interventions may be very different.
  In this example, we could add a node to our causal DAG which represents which (if any) weight loss interventions a person has undergone in order to facilitate proper {term}`identification` and {term}`adjustment`.

Positivity
: Formally, this means that the probability of all relevant treatment values is non-zero.
  Intuitively, this just means that the dataset needs to achieve good coverage of the input space.
  This is of particular importance for binary and categorical inputs when several variables need to be adjusted for, and when handling {doc}`temporal feedback <temporal_feedback>`, as a lack of data can make it impossible to estimate a causal effect.
  When this happens, the test will be {term}`inestimable`.

## Modelling assumptions

As well as the three key assumptions above, each estimator makes its own *modelling assumptions* about the form of the relationships between variables.
For example, the linear regression estimator assumes (by default) that the relationship between the treatment and outcome is a straight line (or a flat hyperplane).
If this is not the case, for example because the true relationship is curved, or because two variables interact, then the estimated causal effect may be unreliable, even if the causal DAG is correct and all relevant variables have been recorded.
Since these assumptions are about the form of the relationships rather than the data itself, they cannot be checked from the causal DAG, and need to come from domain knowledge or careful examination of the data.

% TODO: link to How-to -> Customising estimators and Inferring estimation functions once they exist.

## Why do some tests fail when nothing is wrong?

In the section on [causal DAGs](causal_dag.md#from-causal-dags-to-causal-test-suites), we noted that tests for *missing* edges, which check that there is *no* causal effect between two variables, are often harder to "get to pass" than tests for edges that are present, even when the DAG is correctly specified and the system is implemented correctly.
There are several reasons why this can happen, all of which relate to the data and the way it is analysed.

Very small effects
: With enough data, even a tiny causal effect can be estimated with enough precision that the confidence intervals no longer contain zero.
  This means that tests checking for the absence of a causal effect can fail because of an effect that is statistically significant but too small to matter in practice.
  In such cases, it may be helpful to specify a tolerance, below which effects are considered negligible.

  % TODO: link to How-to -> Customising expected causal effects once it exists.

Unrealistic modelling assumptions
: As discussed [above](#modelling-assumptions), if the estimator does not accurately capture the form of the relationships between variables, the causal effect estimate may be unreliable.
  A test checking for the *presence* of an effect can be fairly robust to this if the causal effect is at least monotonic (i.e. is always positive or always negative).
  However, a test checking for the *absence* of an effect is much more fragile since, {doc}`as previously discussed <causal_dag>`, this represents a much stronger assumption than the presence of an effect.

Unrecorded variables
: If a relevant variable has not been recorded, it cannot be adjusted for, so its effect may show up as an apparent causal effect between other variables.

None of these mean that a failing test should simply be ignored.
Each one is worth investigating to understand whether it reflects a genuine problem with the system, a problem with the DAG, or a limitation of the data or estimator.

% TODO: link to How-to -> Customising test oracles (for tolerances) once it exists.

## How much data is enough?

Where code coverage is a common {term}`test adequacy` metric for traditional testing techniques, it has been shown to be a [poor metric](https://ieeexplore.ieee.org/document/10638595) for the kinds of systems that causal testing is intended to test.
As with any statistical technique, the trustworthiness of causal test results is entirely dependent on the data used to evaluate them, but it can be difficult to tell whether the data you have is sufficient.
Fortunately, our {doc}`causal test adequacy <test_adequacy>` measurement can give an indication.
