# Causal effect estimates

When a causal test is evaluated, the Causal Testing Framework uses the test data to *estimate* the causal effect of the treatment variable on the outcome variable.
This estimate is then compared against the expected causal effect, which serves as the {term}`test oracle`, to decide whether the test passes or fails.

A causal effect estimate is made up of two parts.
The first is the estimate itself: a single number which represents the point value of the {term}`effect measure`.
The second is the {term}`confidence intervals`, which tell us how uncertain that guess is.
When deciding whether a test passes, the Causal Testing Framework usually checks the confidence intervals rather than just the estimate.
This means that the test outcome takes into account the uncertainty that comes from the stochasticity of the system and the limited amount of data.
This page explains what the confidence intervals mean, and how to interpret statements such as "the confidence intervals contain zero".

## What a confidence interval is

A confidence interval is a range of values, calculated alongside the point estimate, which captures how uncertain the estimate is.
Informally, it can be thought of as the range of values for the *true* causal effect that are plausible, given the data we have.
Values inside the interval are consistent with the data; values outside it are not.

The Causal Testing Framework calculates 95% confidence intervals by default, which correspond to a "p-value" of 0.05.
The "95%" describes how reliable the procedure for calculating the interval is.
If we were to repeat the whole process many times, collecting fresh data and calculating a new interval each time, about 95% of those intervals would contain the true causal effect.

Two main factors affect how wide the interval is.
First, more data tends to lead to narrower confidence intervals, since the noise tends to average out.
However, this only works up to a point, because noisier systems lead to wider intervals.
This makes it difficult to tell how (or indeed whether) collecting additional system executions will change the confidence intervals.
This is what, our {doc}`causal test adequacy <test_adequacy>` measurement is designed to do.


## A small example

Suppose we want to test that increasing the infection rate in an epidemiology model increases the number of people who become infected.
After running the model a number of times at different infection rates, we estimate that increasing the infection rate by one unit increases the number of infections by 1,500 people, with a 95% confidence interval of 900 to 2,100.

Every value in this interval is positive.
In other words, the data is consistent with the infection rate increasing the number of infections by anywhere between 900 and 2,100 people, but it is *not* consistent with there being no effect, since zero is not in the interval.
This is what is meant by "the confidence intervals do not contain zero", and is how the Causal Testing Framework checks for the presence (or a particular direction) of a causal effect.

If the confidence interval had instead been −400 to 800, zero *would* be inside the interval.
In this case, the data is consistent with a small negative effect, a small positive effect, or no effect at all.
We cannot confidently say that there is an effect, so a test expecting some effect would fail and a test expecting no effect would pass.

The figure below shows four different estimates of the effect of the infection rate, each with its 95% confidence interval.
Estimates A and B are the two from the example above.
The dashed line marks zero (i.e. no effect).

```{figure} ../_static/images/confidence-intervals.svg
:alt: Four effect estimates with their confidence intervals. A and C lie entirely above and below zero respectively. B and D both cross zero, with D being much wider.
:width: 100%

A: the interval is entirely above zero, so we can be confident that there is a positive effect.
B: the interval contains zero, so we cannot rule out there being no effect.
C: the interval is entirely below zero, so we can be confident that there is a negative effect.
D: the estimate is quite large, but the interval is very wide (e.g. because there was very little data), so it still contains zero.
```

## Multiplicative effect measures

For additive {term}`effect measures`, such as the {term}`ATE` which we implicitly used in the example above, "no effect" corresponds to a value of zero, since adding zero to the outcome doesn't change it.
For multiplicative {term}`effect measures`, such as the {term}`risk ratio`, "no effect" corresponds to a value of one, since multiplying the outcome by one doesn't change it.
For example, a risk ratio of 1.3 means that the outcome is 30% more likely under the intervention.
If its confidence interval is 1.1 to 1.5, then every plausible value represents an increase, so we can be confident that there is a positive effect.
If its confidence interval is 0.9 to 1.8, then the interval contains one, so we cannot rule out there being no effect.

## Points to remember

As discussed in the [test data](test_data.md#why-do-some-tests-fail-when-nothing-is-wrong) section, with enough data, the interval can become narrow enough to exclude zero, even if the estimated effect is so tiny that it is of no practical importance.
To mitigate this, it can be helpful to specify a tolerance, so that very small effects are still treated as "no effect".

% TODO: Link to customising causal effects how-to when it exists.

Since 95% intervals will miss the true point estimate value about 5% of the time, we might expect a test expecting no effect would still be expected to fail around one time in twenty, simply by chance.
For large test suites, it is therefore normal to see a small number of failures that are not caused by faults in the system.
Under such circumstances, you may find it helpful to use 99% confidence intervals, or even higher.

## Further reading

Interested readers may find the following resources helpful.

- [Wikipedia: Confidence interval](https://en.wikipedia.org/wiki/Confidence_interval) gives a more technical overview, including common misunderstandings.
- Chapter 10 of [Causal Inference: What If](https://miguelhernan.org/whatifbook) by Hernán and Robins discusses random variability specifically in the context of causal inference.

% TODO: link to How-to -> Customising test oracles once it exists, for the built-in expected causal effects and tolerances.
