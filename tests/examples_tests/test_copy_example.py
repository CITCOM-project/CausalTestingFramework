"""
This module tests listing the bundled examples and copying them into a working directory.
"""

from importlib import resources

import pytest

from causal_testing.examples import copy_example, list_examples


def assert_example_copied(name, output_dir):
    """
    Assert that the output directory contains an exact copy of each of the files for the given example.
    """
    source_dir = resources.files("causal_testing.examples").joinpath(*name.split("."))
    sources = [f for f in source_dir.iterdir() if f.is_file() and f.name != "__init__.py"]
    assert sources, f"No files found for example {name}"
    for source in sources:
        assert (output_dir / source.name).read_bytes() == source.read_bytes(), source.name


def test_list_examples():
    """
    Test that all the bundled examples are found, including nested ones, and that package directories which are not
    examples themselves (e.g. covasim) are not listed.
    """
    assert list_examples() == [
        "covasim.disease_variants",
        "covasim.vaccinating_elderly",
        "lr91",
        "poisson_line_process",
    ]


def test_copy_example(tmp_path):
    """
    Test that the example files are copied, without the package machinery.
    """
    paths = copy_example("covasim.disease_variants", tmp_path)
    assert {p.name for p in paths} == {"dag.dot", "observational_data.csv", "smt_data.csv"}
    assert {p.name for p in tmp_path.iterdir()} == {"dag.dot", "observational_data.csv", "smt_data.csv"}
    assert_example_copied("covasim.disease_variants", tmp_path)


def test_copy_example_creates_output_dir(tmp_path):
    """
    Test that the output directory is created if it does not exist.
    """
    output_dir = tmp_path / "new" / "dir"
    copy_example("lr91", output_dir)
    assert_example_copied("lr91", output_dir)


def test_copy_example_unknown(tmp_path):
    """
    Test that an unknown example name raises an error listing the available examples.
    """
    with pytest.raises(ValueError, match="Unknown example 'not_an_example'.*lr91"):
        copy_example("not_an_example", tmp_path)


def test_copy_example_no_overwrite(tmp_path):
    """
    Test that existing files are not overwritten by default, and that nothing is copied in this case.
    """
    (tmp_path / "dag.dot").write_text("my dag")
    with pytest.raises(FileExistsError, match="dag.dot"):
        copy_example("lr91", tmp_path)
    assert (tmp_path / "dag.dot").read_text() == "my dag"
    assert {p.name for p in tmp_path.iterdir()} == {"dag.dot"}


def test_copy_example_overwrite(tmp_path):
    """
    Test that existing files are overwritten when requested.
    """
    (tmp_path / "dag.dot").write_text("my dag")
    copy_example("lr91", tmp_path, overwrite=True)
    assert_example_copied("lr91", tmp_path)
