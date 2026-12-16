# Anatomy of a test

A {term}`causal test case` asserts the expected change in an {term}`outcome variable` that applying an {term}`intervention` to the {term}`treatment variable` should cause.
Causal test cases can be as simple as "`X` has a causal effect on `Y`" or as complex as "`Y` should triple when we change `X` from 3 to 4 while `Z` is held constant at 8".
Interested readers can find a formal definition and extended explanation in our [2024 paper](https://doi.org/10.1145/3607184).

A key difference between causal testing and traditional unit testing is that, with causal testing, the test cases are completely separate entities from the data used to evaluate them.
In traditional testing, the two are often treated as synonymous: a test case represents a single execution of the system under test with a particular configuration.
By contrast, causal test cases represent statistical properties so must be evaluated with respect to *multiple executions* of the system.
The main such advantage of this is that it allows the same set of system executions to be re-used to evaluate *multiple* causal tests.
Similarly, the same test cases (i.e. statistical properties) can be evaluated using multiple datasets.
This can be useful when, e.g. calibrating a model to real-world data.

## Components of a test case

Causal test cases have three main components.

Estimator
: The estimator defines the form of the causal relationship under test and how the causal effect will be estimated.
  This is where the treatment and outcome variables are recorded, as well as any variables that must be {term}`adjusted <adjustment>` for to calculate an unbiassed effect estimate.
  When tests are generated from a causal DAG, the Causal Testing Framework chooses an estimator automatically based on the datatype of the outcome variable, and works out the {term}`adjustment set` from the DAG.
  Linear regression is used for numerical outcomes; logistic regression is used for boolean outcomes; and multinomial regression is used for categorical outcomes.
  In general, you won't need to change this, but there are situations where a different estimator, or a refined version of the default one, may be desirable.

% TODO: link to How-to -> Customising estimators, and the IV and IPCW how-to guides once they exist.

Effect measure
: The {term}`effect measure` is the causal effect that will be estimated.
  One such metric is the {term}`average treatment effect`, which is the additive difference in the {term}`outcome variable` that we expect to observe as a result of our {term}`intervention`.
  Another such metric is the {term}`risk ratio`, which is the multiplicative difference.
  Different estimators support different effect measures.
  For example, tests generated from a DAG use the {term}`unit average treatment effect` of the treatment variable in a linear regression model for numerical outcomes, and the {term}`unit odds ratio` for boolean and categorical outcomes.

Expected causal effect
: The expected causal effect serves as the {term}`test oracle`.
  It defines the value of the {term}`effect measure` that we expect to see.
  For example, we may expect our intervention to cause our outcome variable to decrease by 3, or become 4 times larger.
  Alternatively, we may not be able to specify the causal effect so precisely and so could validate that the effect measure is positive or negative, or even just that there is some change or no change.
  Tests generated from a DAG automatically test for some change or no change, since these relationships are implied by the presence and absence of edges in the DAG.
  We highly recommend that you refine these relationships if you have sufficient knowledge of your system.

  % TODO: link to How-to -> Customising causal effects once they exist.

In addition to these three main components, you can also give each test case a name, for easy recognition.
Test cases can also be individually skipped, which can be useful if particular test cases are known to be problematic in some way, for example taking a long time to run.
Finally, each test case can have a *query*, which filters the data before the causal effect is estimated (e.g. `age > 18`).
This can be useful if a causal relationship is only expected to hold for a particular subset of the data.

## Test results

The components above are all specified *before* a test is run.
When a test is run, the *result* records the outcome of the test and the information used to reach it.

Test outcome
: Each test has one of three outcomes.
  The test **passes** if the estimated causal effect matches the expected causal effect, and **fails** otherwise.
  If there was insufficient data to estimate a causal effect at all (or some other error occurs during test evaluation), the test is {term}`inestimable`.
  In this case, the result also records the error message explaining why the effect could not be estimated.

Effect estimate
: The estimated value of the effect measure, along with its {term}`confidence intervals`.
  See {doc}`effect_estimates` for an explanation of what these mean and how they are used to decide the test outcome.
  For categorical treatment variables, there is a separate estimate for each category.
  For numerical treatment variables, the result also records the *direction* of the effect (positive, negative, or neither).
  This is useful for understanding *why* a test failed.
  For example, if a test expecting a positive effect fails, it is useful to know whether the estimated effect was negative or whether there was simply no significant effect at all.

Causal test adequacy
: Optionally, the Causal Testing Framework can also measure the {doc}`causal test adequacy <test_adequacy>` of each test.
  This gives an indication of how much you can trust the test outcome, given the data you have.
  Because it involves repeatedly re-evaluating the test on resampled data, it can be quite computationally expensive to calculate, so is not calculated by default.

An example of a test case, after it has been run, is shown below.
Here, we are testing that `location` has a causal effect on `average_age` in Covasim.
Since `location` is a categorical variable, there is a separate effect estimate for each location, of which we only show the first few.

```javascript
{
  "name": "location -> average_age",
  "skip": false,
  "effect_measure": "coefficient",
  "query": null,
  "expected_causal_effect": {
    "name": "SomeEffect",
    "effect_type": "direct"
  },
  "estimator": {
    "name": "LinearRegressionEstimator",
    "treatment_variable": "location",
    "outcome_variable": "average_age",
    "alpha": 0.05,
    "formula": "average_age ~ location"
  },
  "result": {
    "outcome": "PASS",
    "passed": true,
    "effect_estimate": {
      "effect_measure": "coefficient",
      "effect_estimate": {
        "location[T.albania]": 16.170033333333496,
        "location[T.angola]": -1.2425000000000292,
        ...
      },
      "ci_low": {
        "location[T.albania]": 16.159139688226144,
        "location[T.angola]": -1.2533936451073817,
        ...
      },
      "ci_high": {
        "location[T.albania]": 16.180926978440848,
        "location[T.angola]": -1.2316063548926768,
        ...
      }
    }
  }
}
```

Even for moderately sized test suites, it quickly becomes impractical to manually examine the results in this form.
To aid in the interpretation of causal test results, the Causal Testing Framework provides a graphical dashboard with interactive plots.

% TODO: link to How-to -> How to use the visualisation dashboard once it exists.
