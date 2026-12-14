"""
Example systems, causal DAGs, and data for use in tutorials and the documentation.

Each example lives in its own subpackage containing (at least) a ``dag.dot`` file. The data files for an example can be
copied into a working directory using :func:`copy_example` or, from the commandline, using
``causal-testing setup-example NAME``.
"""

from importlib import resources
from importlib.resources.abc import Traversable
from pathlib import Path

ROOT = "causal_testing.examples"

# Files and directories within an example that are package machinery rather than example material.
_IGNORED = {"__init__.py", "__pycache__"}


def _find_examples(directory: Traversable, prefix: str = "") -> dict[str, Traversable]:
    """
    Recursively find the examples within a directory. An example is any directory containing a ``dag.dot`` file.

    :param directory: The directory to search.
    :param prefix: The dotted name of the directory, relative to the examples package.
    :return: A dictionary mapping example names (e.g. ``covasim.disease_variants``) to their directories.
    """
    examples = {}
    for child in directory.iterdir():
        if not child.is_dir() or child.name in _IGNORED:
            continue
        name = f"{prefix}{child.name}"
        if child.joinpath("dag.dot").is_file():
            examples[name] = child
        examples.update(_find_examples(child, f"{name}."))
    return examples


def list_examples() -> list[str]:
    """
    List the names of the available examples.

    :return: A sorted list of example names, e.g. ``["covasim.disease_variants", "lr91", ...]``.
    """
    return sorted(_find_examples(resources.files(ROOT)))


def copy_example(name: str, output_dir: str | Path = ".", overwrite: bool = False) -> list[Path]:
    """
    Copy the files for an example (causal DAG, data, etc.) into a directory so they can be used and modified without
    touching the installed package.

    :param name: The name of the example, as given by :func:`list_examples`.
    :param output_dir: The directory to copy the files into. This is created if it does not exist. Defaults to the
                       current working directory.
    :param overwrite: Whether to overwrite files that already exist in the output directory. Defaults to False.
    :return: The paths of the copied files.
    :raises ValueError: If there is no example called ``name``.
    :raises FileExistsError: If any of the files already exist in the output directory and ``overwrite`` is False.
                             In this case, no files are copied.
    """
    examples = _find_examples(resources.files(ROOT))
    if name not in examples:
        raise ValueError(f"Unknown example '{name}'. Available examples are: {sorted(examples)}")

    # Only copy the example's own files, not nested examples or package machinery
    files = [f for f in examples[name].iterdir() if f.is_file() and f.name not in _IGNORED]

    output_dir = Path(output_dir)
    targets = [output_dir / f.name for f in files]
    existing = [str(t) for t in targets if t.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            f"The following files already exist: {sorted(existing)}. Use overwrite=True to replace them."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    for source, target in zip(files, targets):
        target.write_bytes(source.read_bytes())
    return sorted(targets)
