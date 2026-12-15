# Causal DAG

As in traditional software testing, the specification defines the expected behaviour of the system.
In the Causal Testing Framework, this specification takes the form of a {term}`directed acyclic graph` (DAG) that sets out the expected causal relationships between variables in a system.
To do this, we use the [DOT language](https://graphviz.org/docs/layouts/dot), which provides an intuitive text-based representation of DAGs in which an edge from node `X` to `Y` is specified as `X -> Y;`.

As an example, consider the DAG for the {doc}`vaccinating the elderly tutorial <../tutorials/testing_causality_paper/covasim_vaccinating_elderly>`.
This scenario has two inputs `vaccine` and `max_doses` and three outputs `cum_vaccinations`, `cum_vaccinated`, and `cum_infections`.
We do not expect `max_doses` to have a causal effect on any of the outputs since this remains constant throughout modelling scenario.

```{graphviz} ../../../causal_testing/examples/covasim/vaccinating_elderly/dag.dot
:alt: Causal DAG of the vaccinating the elderly modelling scenario
:caption: **Figure:** Example causal DAG for the vaccinating the elderly example.
```

```{literalinclude} ../../../causal_testing/examples/covasim/vaccinating_elderly/dag.dot
:language: graphviz
:caption: The DOT representation of the causal DAG above.
```

## Specifying causal DAGs

Unfortunately, there is very little universally applicable guidance for specifying a DAG, since the expected relationships will vary greatly between systems.
However, if you are in doubt as to whether an edge should be included between a pair of variables, the [advice from the causal inference community](https://miguelhernan.org/whatifbook) is to include the edge.
It is a stronger assumption to exclude an edge (which signifies a known independence between two variables) than to include one (which signifies the possibility of a causal effect).
While you can use our {doc}`causal discovery <causal_discovery>` tools to infer a DAG from a dataset, you should not use this for causal testing without careful examination and validation of the inferred relationships to ensure that they are sensible and meaningful.

It is also worth including "isolated" nodes in the DAG, like `max_doses` above.
Even if the node has no causal relationships, it is still worth checking that the independences hold as expected.
Indeed, while testing the above scenario, we found a [real bug](https://github.com/starsimhub/covasim/issues/370) in Covasim, which was subsequently fixed.

## Causal identification

A key step in the evaluation of causal test cases is {term}`identification`.
The Causal Testing Framework carries out this process entirely automatically, so you do not need to know the technicalities of this to perform causal testing.
Interested readers can find a technical explanation [here](https://miguelhernan.org/whatifbook), but the process essentially involves inspecting the causal relationships in the DAG and picking out variables which should be *adjusted for* in order to calculate an unbiassed causal effect.

The intuition is embedded in the old adage "correlation does not necessarily imply causation".
A real-world example of this is that we would not expect the number of fans sold on any particular day to have a direct causal effect on the number of ice creams sold --- there is nothing about owning a fan that would inherently compel anyone to buy ice cream.
However, there will be a *correlation* between the two, since both are more likely to be sold when it is hot outside.
Therefore, to test the absence of causality, we must take temperature into account when estimating the causal effect.

In the causal testing framework, the causal DAG not only serves as the specification, but also to perform this identification.
The key benefit of this is that it allows us to use pre-existing datasets that were not specially curated for testing while still maintaining trustworthy test outcomes.
Therefore, it is important that all relevant variables are recorded in the DAG, even if they are missing from the data or cannot be meaningfully recorded.
While this may occasionally require {doc}`special estimation techniques <../modules/causal_estimate>` to adjust for unobserved variables, and may occasionally result in untestable relationships, it prevents biassed causal effect estimates from leading to untrustworthy test outcomes.

% TODO: point the special estimation techniques link at the IV how-to guide once it exists.

### Sources of bias

When we estimate the causal effect of a {term}`treatment variable` `X` on an {term}`outcome variable` `Y`, the other variables in the DAG can bias our estimate in several different ways.
The most common are summarised below.
You do not need to remember these, since the Causal Testing Framework works out what to do automatically from the DAG, but they help to explain why the DAG needs to include all of the relevant variables, and why the framework sometimes adjusts for some variables but not others.

Confounders
: A confounder `Z` is a common cause of both `X` and `Y` (`X <- Z -> Y`).
  Temperature in the example above is a confounder: it causes both fan sales and ice cream sales.
  If we do not adjust for a confounder, we will see an association between `X` and `Y` even if `X` has no causal effect on `Y`.
  Confounders must therefore be *included* in the {term}`adjustment set`.

  ```{graphviz}
  :caption: **Figure:** The causal structure of confounding, where `Z` confounds the causal effect of `X` on `Y`.

  digraph confounding {
      rankdir=LR;
      node [shape=ellipse];

      cz [label="Z"]; cx [label="X"]; cy [label="Y"];
      cz -> cx;
      cz -> cy;
  }
  ```

Mediators
: A mediator `M` lies on a causal path from `X` to `Y` (`X -> M -> Y`).
  For example, increasing the infectiousness of a disease will increase the number of people who are infected each day, which will in turn increase the total number of infections.
  Adjusting for a mediator "blocks" the part of the causal effect that flows through it.
  Whether this is the right thing to do depends on the question we are asking.
  If we are interested in the *total* effect of `X` on `Y`, we must not adjust for mediators.
  If we are interested in the *direct* effect of `X` on `Y` (i.e. the effect that does not go via any other variable in the DAG), we must adjust for them.

  ```{graphviz}
  :caption: **Figure:** The causal structure of mediation, where `M` is the mediator of the causal effect of `X` on `Y`.

  digraph  mediation {
      rankdir=LR;
      node [shape=ellipse];

      mx [label="X"]; mm [label="M"]; my [label="Y"];
      mx -> mm -> my;
  }
  ```

Colliders
: A collider `C` is a common *effect* of `X` and `Y` (`X -> C <- Y`).
  Unlike confounders, colliders must *not* be adjusted for, since doing so introduces a spurious association between `X` and `Y`.
  To see why, suppose that both talent and luck lead to success.
  If we only look at successful people, those with less talent must have had more luck, and vice versa, so we would see a (negative) association between talent and luck even though one does not cause the other.

  ```{graphviz}
  :caption: **Figure:** The causal structure of collision, where `C` is the collider.

  digraph SourcesOfBias {
      rankdir=LR;
      node [shape=ellipse];

      kx [label="X"]; kc [label="C"]; ky [label="Y"];
      kx -> kc;
      ky -> kc;
  }
  ```

In larger DAGs, these structures combine in complex ways.
For example, a single variable can be a confounder for one pair of variables and a collider for another.
This is why it is important to perform identification systematically using the DAG rather than relying on intuition, and why the Causal Testing Framework automates this process.
Where there are several valid adjustment sets, the framework uses a {term}`minimal adjustment set` by default, since this means fewer variables need to be recorded and taken into account.
However, the adjustment set you use can have a significant effect on the reliability and precision of your causal effect estimate, so you may sometimes need to refine this.

% TODO: link to How to -> Customising estimators once it exists.

## Interaction and effect modification

A causal DAG tells us which variables cause which, but not *how*.
For example, the edges `X -> Y` and `Z -> Y` tell us that `Y` depends on both `X` and `Z`, but they do not tell us whether the effects of `X` and `Z` simply add up, or whether they combine in a more complicated way.
Two related ideas are important here:

Interaction
: Two variables `X` and `Z` *interact* if the effect of changing both of them together is different to the sum of the effects of changing each one individually.
  Interaction is about *joint interventions* on multiple variables, both of which are causes of the outcome.
  For example, taking certain drugs with grapefruit juice can be extremely dangerous.
  Both are perfectly safe on their own; it is only when they are combined that the problem occurs.

Effect modification
: The effect of `X` on `Y` is *modified* by `Z` if it differs across different values of `Z`.
  For example, a vaccine might be more effective in younger people than in older people.
  Here, `Z` (age) does not need to be something we can intervene on, or even a cause of `Y`.
  It just needs to be associated with a difference in the effect of `X` on `Y`.

Since neither interaction nor effect modification is shown in the DAG, information about them has to come from domain knowledge.
If you know (or suspect) that variables interact, or that the effect of a treatment varies across different groups, you can tell the Causal Testing Framework to take this into account when estimating causal effects.
Our [2025 paper](https://doi.org/10.1145/3756681.3756967) shows how interaction terms can be used to estimate the effects of interacting variables.
If these are not taken into account, the estimated causal effect will be an *average* over all of the different combinations, which may hide important differences in behaviour.

% TODO: link to How-to -> Customising estimators once it exists.

## From causal DAGs to causal test suites

As well as specifying the expected behaviour of a system, a causal DAG implies a set of {term}`causal test cases <causal test case>` that can be used to check whether the system actually behaves this way.
This correspondence is explained in detail in our [2023 paper](https://doi.org/10.1109/ICST57152.2023.00023), but the essential idea is that the DAG makes two kinds of claims about the system, each of which can be tested:

- **Each edge `X -> Y` is a claim that `X` *might* directly cause `Y`.**
  This gives rise to a test case which checks that `X` has a direct causal effect on `Y`.
- **Each *missing* edge between `X` and `Y` is a claim that `X` does *not* directly cause `Y`.**
  This gives rise to a test case which checks that `X` has no direct causal effect on `Y`, once the appropriate variables have been adjusted for.

Recall from the section on [specifying causal DAGs](#specifying-causal-dags) that excluding an edge is the stronger assumption.
The tests for missing edges are therefore often the more informative ones, since they check for causal relationships that should not exist.
If one of these tests fails, it suggests that either the system may introduce an unexpected causal relationship, or that the DAG may be missing an edge.
However, our experience from developing and evaluating the framework suggests that such tests are also often harder to "get to pass" than tests for `X -> Y` edges, even when the DAG is correctly specified and the system is implemented correctly.
The section on [test data](test_data.md#why-do-some-tests-fail-when-nothing-is-wrong) explains some of the reasons for this.

The Causal Testing Framework can generate the full suite of tests implied by a DAG automatically, and will work out the appropriate adjustment set for each one.
You can then customise and refine these tests to suit your needs.
Because each test is defined in terms of the direct causal effect between a pair of variables, a failing test points directly to the relationship that is not as expected.
See {doc}`anatomy_of_a_test` for more details about what each test contains.

% TODO: link to Get started -> Generating tests once it exists.
