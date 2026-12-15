# Motivation

From predicting the weather to simulating disease transmission, scientific software plays an increasingly pivotal role in developing scientific understanding that informs our everyday lives.
However, they are also some of the most difficult software systems to properly test.
They have large, complex input spaces, are computationally expensive to run, often rely on stochastic black-box components, and are applied in exploratory contexts where the expected outcomes are not known.
From a practical standpoint, the time and effort that can be dedicated to testing is often limited, making it important to maximise the efficiency of the limited number of test runs we are able to perform.

This page walks through why conventional testing techniques struggle with this kind of software, and how causal testing helps.
It is adapted from our [RSECon26 walkthrough](https://doi.org/10.5281/zenodo.22146908).

## A motivating example

[Covasim](https://covasim.org/) is a stochastic agent-based simulator for performing COVID-19 analyses.
It has been used to inform research studies and policy decisions in multiple countries including the US, UK, and Australia, so it is important to make sure the model is working properly.

:::{note}
Covasim is already well tested.
We simply use it here to illustrate the challenges of testing complex software, and the solutions offered by causal testing.
:::

Covasim presents several challenges that are typical of scientific software:

- It was developed in an exploratory context, so we do not know the expected output (e.g. the number of infections) for any particular configuration in advance.
  If we did, there would be no need for the model!
- It is *nondeterministic*: its output can be random, and is not necessarily repeatable.
- It has a large number of input and output parameters, with complex interactions.
  Some of these parameters are internal and cannot be directly manipulated.
- It can take a long time to run, so the number of times we can run it is limited.

## Conventional testing

Suppose we run Covasim with its default settings for the UK and observe 10,800 infections.
A conventional (regression) test might then look something like this.

```python
EXPECTED_VALUE = 10800

def test_run_uk():
    sim = cv.Sim(location="UK", beta=0.016, pop_type="hybrid")
    sim.run()
    assert cumulative_infections(sim) == EXPECTED_VALUE
```

But how do we know to expect 10,800?
If we run the exact same simulation five more times with different random seeds, we get 10,800, 14,469, 13,426, 10,943, and 13,273 infections.
So which is correct?

A naive solution is to add a tolerance, and assert that the output is *approximately* equal to the expected value.
However, with a 10% tolerance, the test still fails on the second run.
In fact, we need a tolerance of 40% to get the test to pass.
This leaves us with two questions:

1. Is this *expected*?
2. Is this test *meaningful*?

More fundamentally, we still have no way of knowing in advance what our expected value or tollerance should be.
This is known as the [test oracle problem](https://en.wikipedia.org/wiki/Test_oracle), and it is particularly acute for scientific software.

## Metamorphic testing

Instead of testing that a simulation run of Covasim should lead to a particular number of infections when run with a particular set of parameter values, we can test that *changing* a particular parameter leads to a corresponding *change* in the number of infections.
This is known as [metamorphic testing](https://en.wikipedia.org/wiki/Metamorphic_testing).
For example, the `beta` parameter of Covasim controls the "infectiousness" of the disease.
Intuitively, if we increase the infectiousness, we would expect more people to be infected, as long as the other parameters remain unchanged.
In other words, we want to validate that `beta` has a *positive causal effect* on the number of infections.

This means we don't need to know the *exact* number of infections we expect to see, but is still prone to error if we only compare individual runs of the model.
When we compare realistic values `beta=0.016` and `beta=0.017`, we find that the higher `beta` value sometimes leads to *fewer* infections than the corresponding run with the lower `beta` value.
Does this mean that there is a problem?
Not necessarily: Covasim is inherently stochastic, so we would expect individual runs to vary.
Instead, we need to compare statistical *distributions*.

## Statistical metamorphic testing

Instead of testing individual values, *statistical* metamorphic testing tests statistical properties of *populations* of runs.
For example, rather than comparing individual runs, we could compare the *mean* number of infections across several runs with each value of `beta`.
With five runs each for `beta=0.016` and `beta=0.017`, the mean number of infections is indeed higher for the higher `beta` value, as expected.
However, five runs is not enough to be statistically significant.
To have any real confidence in the outcome, we need at least 30 runs for each `beta` value.
On a standard laptop, it takes about 10 seconds to collect this data.
While this is feasible for any individual pair of parameter values, it does not scale to the number of runs needed to rigorously test the model.

To extend the example, Covasim supports 202 different countries.
If we wanted to test that the effect of `beta` holds for every *pair* of countries, there are 20,301 combinations, which would take more than two days to run at ten seconds each.
Covasim has more than 60 parameters, many of which are complex objects with their own sub-parameters.
If we only change one variable value at once, collecting the data to test all of the relationships of interest could take months!

The fundamental problem is that each statistical metamorphic test needs its own carefully controlled set of runs, so the cost of testing grows with every property we want to test.

## Causal testing

The Causal Testing Framework alleviates this problem by allowing us to *reuse* data.
Rather than collecting a carefully controlled set of runs for each property under test, causal testing uses [statistical causal inference](https://en.wikipedia.org/wiki/Causal_inference) to estimate causal effects from a single, general-purpose set of runs.
This could be a set of randomly configured runs, or even pre-existing data that was collected for some other purpose.
The process of collecting data is completely separate from the process of performing the tests, so the same data can be used to evaluate many different tests.

Causal Testing centres around the {doc}`causal DAG <causal_dag>`, which lays out the expected causal relationships between the variables in the system.
This serves two purposes.
Firstly, it acts as a specification of the expected behaviour of the system, from which a suite of causal test cases can be derived.
Secondly, it tells the Causal Testing Framework which other variables need to be taken into account when estimating each causal effect, so that the test outcomes are not biassed by the way the data was collected.

In our [2023 paper](https://doi.org/10.1145/3607184), we showed that causal testing can reach the same conclusions as statistical metamorphic testing using a fraction of the number of runs.
For example, our tests of how the infectiousness of different COVID-19 variants affects the number of infections in each of the locations Covasim can simulate closely matched the results of 9,360 purpose-built runs, using as few as around 200 runs with random configurations, which could then be reused to test other properties.

% TODO: double check the year of the TOSEM paper (doi 10.1145/3607184) and link to the covasim_disease_variants worked example once the worked examples have moved.

You do not need to be familiar with causal inference to use the Causal Testing Framework, since the technical parts can all be handled automatically "under the hood".
Throughout this documentation, we will gently and informally introduce the various concepts that are necessary to understand and use the framework.
Interested readers are invited to check out the following additional resources for a more detailed introduction.

- [The Book of Why](https://bayes.cs.ucla.edu/WHY) provides a "pop science" introduction and motivation to causal inference.
- [Causal Inference in Statistics: A Primer](https://bayes.cs.ucla.edu/PRIMER/) provides a slightly more technical, yet still mostly approachable introduction.
- [What If](https://miguelhernan.org/whatifbook) provides formal definitions and examples intended for those with a statistical background.
- [Causality: Models, Reasoning, and Inference](https://bayes.cs.ucla.edu/BOOK-2K/) highly technical reference material with formal definitions, proofs, and mathematical details. It is not for the faint of heart!

## Disambiguation

The term "causal testing" is also used by [Johnson et al. (2020)](https://doi.org/10.1145/3377811.3380377) to describe a different technique with a different purpose.
Their technique helps developers to *debug* a failing test by finding similar inputs that do not lead to the failure, so the developer can see what caused it.
By contrast, the Causal Testing Framework is primarily intended for testing that the causal relationships between the variables in a system are as expected, using statistical causal inference to estimate causal effects from execution data.
While the Causal Testing Framework does support the discovery of test inputs that lead to failure, this is not its core functionality, and it is not an implementation of Johnson et al.'s technique.

% TODO: Link to the CausalCut tutorial here when it exists.
