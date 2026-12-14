"""This module tests the command line interface."""

import json
import re
from importlib import resources

import pytest

from causal_testing.__main__ import main


def test_parse_args_test(tmp_path, monkeypatch, dag_path, data_path, test_cases_path):
    """Test that the `test` command runs the given test cases and writes the results file."""
    monkeypatch.setattr(
        "sys.argv",
        [
            "causal_testing",
            "test",
            "--dag-path",
            dag_path,
            "--data-paths",
            data_path,
            "--test-config",
            test_cases_path,
            "--output",
            str(tmp_path / "main.json"),
        ],
    )
    main()
    assert (tmp_path / "main.json").exists()


def test_parse_args_generate_and_test(tmp_path, monkeypatch, dag_path, data_path):
    """Test that `test --generate` generates test cases from the DAG, runs them, and writes the results file."""
    monkeypatch.setattr(
        "sys.argv",
        [
            "causal_testing",
            "test",
            "--dag-path",
            dag_path,
            "--data-paths",
            data_path,
            "--generate",
            "--output",
            str(tmp_path / "main.json"),
        ],
    )
    main()
    assert (tmp_path / "main.json").exists()


def test_parse_args_adequacy(tmp_path, monkeypatch, dag_path, data_path, test_cases_path):
    """Test that `-A` calculates adequacy using the default bootstrap size of 100."""
    monkeypatch.setattr(
        "sys.argv",
        [
            "causal_testing",
            "test",
            "--dag-path",
            dag_path,
            "--data-paths",
            data_path,
            "--test-config",
            test_cases_path,
            "--output",
            str(tmp_path / "main.json"),
            "-A",
        ],
    )
    main()
    with open(tmp_path / "main.json", encoding="utf-8") as f:
        log = json.load(f)
    [executed_test] = [test for test in log if not test.get("skip", False)]
    assert executed_test["result"]["adequacy"]["bootstrap_size"] == 100


def test_parse_args_bootstrap_size(tmp_path, monkeypatch, dag_path, data_path, test_cases_path):
    """Test that `-b` sets the bootstrap size used to calculate adequacy."""
    monkeypatch.setattr(
        "sys.argv",
        [
            "causal_testing",
            "test",
            "--dag-path",
            dag_path,
            "--data-paths",
            data_path,
            "--test-config",
            test_cases_path,
            "--output",
            str(tmp_path / "main.json"),
            "-b",
            "50",
        ],
    )
    main()
    with open(tmp_path / "main.json", encoding="utf-8") as f:
        log = json.load(f)
    [executed_test] = [test for test in log if not test.get("skip", False)]
    assert executed_test["result"]["adequacy"]["bootstrap_size"] == 50


def test_parse_args_bootstrap_size_explicit_adequacy(tmp_path, monkeypatch, dag_path, data_path, test_cases_path):
    """Test that `-b` sets the bootstrap size when adequacy is also explicitly requested with `-A`."""
    monkeypatch.setattr(
        "sys.argv",
        [
            "causal_testing",
            "test",
            "--dag-path",
            dag_path,
            "--data-paths",
            data_path,
            "--test-config",
            test_cases_path,
            "--output",
            str(tmp_path / "main.json"),
            "-A",
            "-b",
            "50",
        ],
    )
    main()
    with open(tmp_path / "main.json", encoding="utf-8") as f:
        log = json.load(f)
    executed_tests = [test for test in log if not test.get("skip", False)]
    assert all(test["result"].get("bootstrap_size", 50) == 50 for test in executed_tests)


def test_parse_args_generate_then_test(tmp_path, monkeypatch, dag_path, data_path):
    """Test that test cases written by the `generate` command can be read and run by the `test` command."""
    monkeypatch.setattr(
        "sys.argv",
        [
            "causal_testing",
            "generate",
            "--dag-path",
            dag_path,
            "--data-paths",
            data_path,
            "--output",
            str(tmp_path / "tests.json"),
        ],
    )
    main()
    assert (tmp_path / "tests.json").exists()
    monkeypatch.setattr(
        "sys.argv",
        [
            "causal_testing",
            "test",
            "--dag-path",
            dag_path,
            "--data-paths",
            data_path,
            "--test-config",
            str(tmp_path / "tests.json"),
            "--output",
            str(tmp_path / "main.json"),
            "-A",
            "-b",
            "50",
        ],
    )
    main()
    with open(tmp_path / "main.json", encoding="utf-8") as f:
        log = json.load(f)
    executed_tests = [test for test in log if not test.get("skip", False)]
    assert all(test["result"].get("bootstrap_size", 50) == 50 for test in executed_tests)


def test_parse_args_generation(tmp_path, monkeypatch, dag_path, data_path):
    """Test that the `generate` command writes the generated test cases to file."""
    monkeypatch.setattr(
        "sys.argv",
        [
            "causal_testing",
            "generate",
            "--dag-path",
            dag_path,
            "--data-paths",
            data_path,
            "--output",
            str(tmp_path / "tests.json"),
        ],
    )
    main()
    assert (tmp_path / "tests.json").exists()


def test_parse_args_discover_malformed_argument(
    tmp_path, monkeypatch, data_path, include_edges_path, exclude_edges_path
):
    """
    Test that `discover` raises an error when a technique keyword argument is not of the form `arg_name=arg_value`.
    """
    monkeypatch.setattr(
        "sys.argv",
        [
            "causal_testing",
            "discover",
            "--technique",
            "HillClimberDiscovery",
            "--data-paths",
            data_path,
            "--output",
            str(tmp_path / "discovered_dag.dot"),
            "--include-edges",
            include_edges_path,
            "--exclude-edges",
            exclude_edges_path,
            "--technique-kwargs",
            "max_iterations 10",
        ],
    )
    with pytest.raises(
        ValueError,
        match=re.escape("Malformed argument max_iterations 10. Should be specified as `arg_name=arg_value`"),
    ):
        main()


def test_parse_args_discover(tmp_path, monkeypatch, data_path, include_edges_path, exclude_edges_path):
    """Test that the `discover` command writes the discovered DAG to file."""
    monkeypatch.setattr(
        "sys.argv",
        [
            "causal_testing",
            "discover",
            "--technique",
            "HillClimberDiscovery",
            "--data-paths",
            data_path,
            "--output",
            str(tmp_path / "discovered_dag.dot"),
            "--include-edges",
            include_edges_path,
            "--exclude-edges",
            exclude_edges_path,
            "--technique-kwargs",
            "max_iterations=10",
            "--variables",
            "test_input",
            "test_output",
        ],
    )
    main()
    assert (tmp_path / "discovered_dag.dot").exists()


def test_parse_args_discover_invalid_technique(
    tmp_path, monkeypatch, data_path, include_edges_path, exclude_edges_path
):
    """Test that `discover` raises an error for an unsupported discovery technique."""
    monkeypatch.setattr(
        "sys.argv",
        [
            "causal_testing",
            "discover",
            "--technique",
            "Invalid",
            "--data-paths",
            data_path,
            "--output",
            str(tmp_path / "discovered_dag.dot"),
            "--include-edges",
            include_edges_path,
            "--exclude-edges",
            exclude_edges_path,
            "--technique-kwargs",
            "max_iterations=10",
            "--variables",
            "test_input",
            "test_output",
        ],
    )
    with pytest.raises(ValueError, match="^" + re.escape("Unsupported technique Invalid.")):
        main()


def test_parse_args_discover_drop_unnamed(tmp_path, monkeypatch, data_path):
    """
    Test that the user is warned of the dropping of unnamed columns.
    """
    monkeypatch.setattr(
        "sys.argv",
        [
            "causal_testing",
            "discover",
            "--technique",
            "HillClimberDiscovery",
            "--data-paths",
            data_path,
            "--output",
            str(tmp_path / "discovered_dag.dot"),
            "--technique-kwargs",
            "max_iterations=10",
        ],
    )
    with pytest.warns(UserWarning, match=r"Dropping unnamed columns: \['Unnamed: 0'\]"):
        main()


def test_parse_args_evaluation_create_tests(tmp_path, monkeypatch, dag_path, data_path):
    """
    Test that the `evaluate` command generates test cases from the DAG when none are given and writes the results file.
    """
    monkeypatch.setattr(
        "sys.argv",
        [
            "causal_testing",
            "evaluate",
            "--dag-path",
            dag_path,
            "--data-paths",
            data_path,
            "--output",
            str(tmp_path / "results.csv"),
        ],
    )
    main()
    assert (tmp_path / "results.csv").exists()


def test_parse_args_evaluation_read_tests(tmp_path, monkeypatch, dag_path, data_path, test_cases_path):
    """Test that the `evaluate` command uses the given test cases and writes the results file."""
    monkeypatch.setattr(
        "sys.argv",
        [
            "causal_testing",
            "evaluate",
            "--dag-path",
            dag_path,
            "--data-paths",
            data_path,
            "--test-config",
            test_cases_path,
            "--output",
            str(tmp_path / "results.csv"),
        ],
    )
    main()
    assert (tmp_path / "results.csv").exists()


def test_parse_args_setup_example(tmp_path, monkeypatch, capsys):
    """Test that the `setup-example` command copies the example files into the output directory."""
    monkeypatch.setattr(
        "sys.argv",
        ["causal_testing", "setup-example", "covasim.disease_variants", "--output-dir", str(tmp_path)],
    )
    main()
    source_dir = resources.files("causal_testing.examples").joinpath("covasim", "disease_variants")
    out = capsys.readouterr().out
    for name in ["dag.dot", "observational_data.csv", "smt_data.csv"]:
        assert (tmp_path / name).read_bytes() == source_dir.joinpath(name).read_bytes()
        assert f"Created {tmp_path / name}" in out


def test_parse_args_setup_example_force(tmp_path, monkeypatch):
    """Test that the `setup-example` command only overwrites existing files with --force."""
    (tmp_path / "dag.dot").write_text("my dag")
    argv = ["causal_testing", "setup-example", "lr91", "--output-dir", str(tmp_path)]
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(FileExistsError, match="Use --force to replace them"):
        main()
    assert (tmp_path / "dag.dot").read_text() == "my dag"
    monkeypatch.setattr("sys.argv", argv + ["--force"])
    main()
    source_dir = resources.files("causal_testing.examples").joinpath("lr91")
    for name in ["dag.dot", "normalised_results.csv", "results.csv"]:
        assert (tmp_path / name).read_bytes() == source_dir.joinpath(name).read_bytes()


@pytest.mark.parametrize("extra_args", [[], ["--list"]])
def test_parse_args_setup_example_list(monkeypatch, capsys, extra_args):
    """Test that the `setup-example` command lists the examples when no name is given, or --list is passed."""
    monkeypatch.setattr("sys.argv", ["causal_testing", "setup-example"] + extra_args)
    main()
    out = capsys.readouterr().out
    assert "Available examples:" in out
    assert "covasim.disease_variants" in out
