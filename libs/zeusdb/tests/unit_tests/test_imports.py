"""Unit tests for langchain-zeusdb imports and basic functionality."""

import pytest


def test_imports() -> None:
    """Test that all public imports work correctly."""
    from langchain_zeusdb import AsyncZeusDBVectorStore, ZeusDBVectorStore
    from langchain_zeusdb.vectorstores import (
        get_langchain_requirements,
        is_langchain_available,
    )

    assert ZeusDBVectorStore is not None
    assert AsyncZeusDBVectorStore is not None
    assert is_langchain_available() is True
    assert "langchain-core" in get_langchain_requirements()[0]


def test_utility_functions() -> None:
    """Test utility functions without requiring ZeusDB index."""
    from langchain_zeusdb.vectorstores import ZeusDBVectorStore

    # Test static methods that don't need an index
    assert ZeusDBVectorStore._extract_index_dim(None) is None

    # Test vector distance calculation
    v1 = [1.0, 0.0, 0.0]
    v2 = [0.0, 1.0, 0.0]
    distance = ZeusDBVectorStore._cosine_distance(v1, v2)
    assert 0.8 < distance < 1.2  # Should be ~1.0 for orthogonal vectors


def test_convenience_function_validation() -> None:
    """Test that create_zeusdb_vectorstore validates inputs correctly."""
    import pytest

    from langchain_zeusdb.vectorstores import create_zeusdb_vectorstore

    # Should raise ValueError when embedding is None
    with pytest.raises(ValueError, match="embedding function is required"):
        create_zeusdb_vectorstore(texts=["hello"], embedding=None)


def test_installed_package_requires_the_supported_ranges() -> None:
    """Test the ranges the installed package requires."""
    from importlib.metadata import requires

    from packaging.requirements import Requirement
    from packaging.specifiers import SpecifierSet

    requirements = [Requirement(line) for line in requires("langchain-zeusdb") or []]
    found = {requirement.name: requirement.specifier for requirement in requirements}
    assert found["langchain-core"] == SpecifierSet(">=1.3.3,<2.0.0")
    assert found["zeusdb"] == SpecifierSet(">=0.3.0,<0.4.0")


def test_langchain_requirement_admits_the_installed_langchain_core() -> None:
    """Test the LangChain requirement against the installed langchain-core."""
    from importlib.metadata import version

    from packaging.requirements import Requirement
    from packaging.specifiers import SpecifierSet

    from langchain_zeusdb.vectorstores import get_langchain_requirements

    (line,) = get_langchain_requirements()
    requirement = Requirement(line)
    assert requirement.name == "langchain-core"
    assert requirement.specifier == SpecifierSet(">=1.3.3,<2.0.0")
    assert requirement.specifier.contains(version("langchain-core"))


def test_the_store_names_the_package_to_install_without_langchain_core(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test the ImportError a store raises where langchain-core is missing."""
    import importlib.util
    import sys

    import langchain_zeusdb.vectorstores as installed

    for name in list(sys.modules):
        if name == "langchain_core" or name.startswith("langchain_core."):
            monkeypatch.setitem(sys.modules, name, None)
    spec = importlib.util.spec_from_file_location(
        "without_langchain_core", installed.__file__
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.is_langchain_available() is False
    with pytest.raises(ImportError) as caught:
        module.ZeusDBVectorStore(zeusdb_index=None, embedding=None)
    assert str(caught.value) == (
        "ZeusDBLangChain requires langchain-core package.\n"
        "Install with one of:\n"
        "  uv pip install langchain-core\n"
        "  pip install langchain-core"
    )
