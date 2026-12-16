"""Tests of adding, searching, scoring and saving on the ZeusDB engine."""

import collections
import copy
import enum
import fractions
import math
import pathlib
import uuid
import warnings
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings
from zeusdb import VectorDatabase

from langchain_zeusdb.vectorstores import ZeusDBVectorStore, create_zeusdb_vectorstore

DIM = 6
EMBEDDING = DeterministicFakeEmbedding(size=DIM)


def new_index(space: str = "cosine", dim: int = DIM) -> Any:
    """Create an empty ZeusDB index."""
    return VectorDatabase().create("hnsw", dim=dim, space=space)


def new_store(index: Optional[Any] = None, **kwargs: Any) -> ZeusDBVectorStore:
    """Create a store over a given index, or over a new one."""
    if index is None:
        index = new_index()
    return ZeusDBVectorStore(zeusdb_index=index, embedding=EMBEDDING, **kwargs)


def filled_store() -> ZeusDBVectorStore:
    """Create a store that holds five documents."""
    store = new_store()
    store.add_texts(["a", "b", "c", "d", "e"], [{"k": n} for n in range(5)])
    return store


class TableEmbeddings(Embeddings):
    """Embeddings that look up each text in a table."""

    def __init__(self, table: Dict[str, List[float]]) -> None:
        self.table = table

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self.table[text] for text in texts]

    def embed_query(self, text: str) -> List[float]:
        return self.table[text]


WAYS = [
    "add_texts",
    "aadd_texts",
    "add_documents",
    "aadd_documents",
    "from_texts",
    "afrom_texts",
    "from_documents",
    "afrom_documents",
    "create_zeusdb_vectorstore",
]


async def add_by(
    way: str,
    index: Any,
    texts: List[str],
    metadatas: List[Dict[str, Any]],
    ids: Optional[List[Any]] = None,
) -> Optional[List[str]]:
    """Add texts to an index in one of the nine ways.

    Returns:
        The ids the way returns, or None for a way that returns a store.
    """
    documents = [
        Document(page_content=text, metadata=metadata)
        for text, metadata in zip(texts, metadatas)
    ]
    store = new_store(index)
    extra: Dict[str, Any] = {} if ids is None else {"ids": ids}
    if way == "add_texts":
        return store.add_texts(texts, metadatas, **extra)
    if way == "aadd_texts":
        return await store.aadd_texts(texts, metadatas, **extra)
    if way == "add_documents":
        return store.add_documents(documents, **extra)
    if way == "aadd_documents":
        return await store.aadd_documents(documents, **extra)
    if way == "from_texts":
        ZeusDBVectorStore.from_texts(
            texts, EMBEDDING, metadatas, zeusdb_index=index, **extra
        )
    elif way == "afrom_texts":
        await ZeusDBVectorStore.afrom_texts(
            texts, EMBEDDING, metadatas, zeusdb_index=index, **extra
        )
    elif way == "from_documents":
        ZeusDBVectorStore.from_documents(
            documents, EMBEDDING, zeusdb_index=index, **extra
        )
    elif way == "afrom_documents":
        await ZeusDBVectorStore.afrom_documents(
            documents, EMBEDDING, zeusdb_index=index, **extra
        )
    else:
        create_zeusdb_vectorstore(
            documents=documents, embedding=EMBEDDING, zeusdb_index=index, **extra
        )
    return None


REFUSED: Dict[str, Any] = {
    "datetime": datetime(2026, 1, 1),
    "tuple": (1, 2),
    "set": {1, 2},
}


@pytest.mark.parametrize("value", list(REFUSED.values()), ids=list(REFUSED))
@pytest.mark.parametrize("way", WAYS)
async def test_each_way_of_adding_refuses_metadata_zeusdb_does_not_store(
    way: str, value: Any
) -> None:
    index = new_index()
    with pytest.raises(ValueError, match="This call stored no documents"):
        await add_by(way, index, ["kept", "refused"], [{"k": "ok"}, {"k": value}])
    assert index.get_vector_count() == 0


@pytest.mark.parametrize(
    "way", ["add_texts", "aadd_texts", "add_documents", "from_texts"]
)
async def test_ids_that_are_not_str_are_stored_as_str(way: str) -> None:
    index = new_index()
    given: List[Any] = [1, uuid.UUID(int=7)]
    expected = ["1", "00000000-0000-0000-0000-000000000007"]
    returned = await add_by(way, index, ["one", "seven"], [{}, {}], ids=given)
    if returned is not None:
        assert returned == expected
    stored = new_store(index).get_by_ids(expected)
    assert [doc.id for doc in stored] == expected


def test_add_documents_leaves_the_documents_unchanged() -> None:
    documents = [
        Document(page_content="a", metadata={"k": 1}),
        Document(page_content="b", metadata={"k": 2}, id="own"),
    ]
    before = copy.deepcopy(documents)
    assert new_store().add_documents(documents, ids=["x", "y"]) == ["x", "y"]
    assert documents == before


@pytest.mark.parametrize(
    "ids", [["a", "a"], [1, "1"]], ids=["equal", "equal once converted"]
)
def test_adding_refuses_two_documents_that_share_an_id(ids: List[Any]) -> None:
    index = new_index()
    with pytest.raises(ValueError, match="share the id"):
        new_store(index).add_texts(["first", "second"], ids=ids)
    assert index.get_vector_count() == 0


def test_adding_states_what_zeusdb_stored_and_quotes_its_reasons() -> None:
    table = {"fits": [1.0, 0.0], "long": [1.0, 0.0, 0.0]}
    engine_result = new_index(dim=2).add(
        {"ids": ["a", "b"], "vectors": list(table.values()), "metadatas": [{}, {}]}
    )
    reasons = [str(error) for error in engine_result.errors]
    index = new_index(dim=2)
    store = ZeusDBVectorStore(zeusdb_index=index, embedding=TableEmbeddings(table))
    with pytest.raises(ValueError) as caught:
        store.add_texts(list(table), ids=["a", "b"])
    assert reasons
    assert str(caught.value) == "\n".join(
        ["ZeusDB stored 1 of 2 documents and refused 1.", *reasons]
    )
    assert [doc.id for doc in store.get_by_ids(["a", "b"])] == ["a"]


def test_adding_states_what_zeusdb_stored_where_it_keeps_a_held_id() -> None:
    store = new_store()
    store.add_texts(["first"], ids=["a"])
    with pytest.raises(ValueError) as caught:
        store.add_texts(["second", "third"], ids=["a", "b"], overwrite=False)
    lines = str(caught.value).splitlines()
    assert lines[0] == "ZeusDB stored 1 of 2 documents and refused 1."
    assert lines[1].startswith("Vector a:")
    stored = store.get_by_ids(["a", "b"])
    assert [doc.page_content for doc in stored] == ["first", "third"]


def test_adding_passes_on_the_error_zeusdb_raises() -> None:
    index = new_index()
    with pytest.raises(TypeError):
        new_store(index).add_texts(["text"], overwrite="no")
    assert index.get_vector_count() == 0


@pytest.mark.parametrize("way", ["from_documents", "afrom_documents"])
async def test_from_documents_stores_each_document_under_its_own_id(way: str) -> None:
    index = new_index()
    documents = [Document(page_content="a", id="given"), Document(page_content="b")]
    if way == "from_documents":
        store = ZeusDBVectorStore.from_documents(
            documents, EMBEDDING, zeusdb_index=index
        )
    else:
        store = await ZeusDBVectorStore.afrom_documents(
            documents, EMBEDDING, zeusdb_index=index
        )
    assert index.get_vector_count() == 2
    assert [doc.page_content for doc in store.get_by_ids(["given"])] == ["a"]


class Color(enum.Enum):
    RED = "red"


class StrColor(str, enum.Enum):
    RED = "red"


class Level(enum.IntEnum):
    LOW = 1


class HasIndex:
    def __index__(self) -> int:
        return 7


class HasLargeIndex:
    def __index__(self) -> int:
        return 2**63


class HasFloat:
    def __float__(self) -> float:
        return 1.5


Point = collections.namedtuple("Point", "x y")


def nest(depth: int, leaf: Any) -> Any:
    """Wrap a value in lists, depth times."""
    value = leaf
    for _ in range(depth):
        value = [value]
    return value


PARITY: Dict[str, Any] = {
    "str": "plain",
    "empty str": "",
    "str with NUL": "a\x00b",
    "str with a lone surrogate": "a\ud800b",
    "int": 7,
    "bool": True,
    "None": None,
    "float": 1.5,
    "float -0.0": -0.0,
    "float nan": math.nan,
    "float inf": math.inf,
    "int 2**63 - 1": 2**63 - 1,
    "int -2**63": -(2**63),
    "int 2**63": 2**63,
    "int 2**64": 2**64,
    "list": ["a", "b"],
    "empty list": [],
    "nested list": [1, ["a", [None]]],
    "dict": {"a": 1},
    "empty dict": {},
    "nested dict": {"a": {"b": [1, {"c": "d"}]}},
    "OrderedDict": collections.OrderedDict(a=1),
    "dict with an int key": {1: "a"},
    "dict with a lone surrogate key": {"a\ud800": 1},
    "list holding a tuple": [1, (2, 3)],
    "dict holding a datetime": {"a": datetime(2026, 1, 1)},
    "tuple": (1, 2),
    "namedtuple": Point(1, 2),
    "set": {1, 2},
    "frozenset": frozenset({1}),
    "deque": collections.deque([1]),
    "range": range(2),
    "dict keys": {"a": 1}.keys(),
    "bytes": b"ab",
    "bytearray": bytearray(b"ab"),
    "memoryview": memoryview(b"ab"),
    "datetime": datetime(2026, 12, 16, 10, 0),
    "date": date(2026, 12, 16),
    "time": time(10, 0),
    "timedelta": timedelta(seconds=5),
    "Decimal": Decimal("1.5"),
    "Fraction": fractions.Fraction(1, 2),
    "complex": 1 + 2j,
    "UUID": uuid.UUID(int=255),
    "path": pathlib.PurePosixPath("/a/b"),
    "Enum": Color.RED,
    "str Enum": StrColor.RED,
    "IntEnum": Level.LOW,
    "object with __index__": HasIndex(),
    "object with a large __index__": HasLargeIndex(),
    "object with __float__": HasFloat(),
    "object": object(),
    "numpy.float16": np.float16(1.5),
    "numpy.float32": np.float32(1.5),
    "numpy.float32 0.1": np.float32(0.1),
    "numpy.float32 nan": np.float32("nan"),
    "numpy.float64": np.float64(1.5),
    "numpy.int8": np.int8(3),
    "numpy.int64": np.int64(3),
    "numpy.uint64 max": np.uint64(2**64 - 1),
    "numpy.bool_": np.bool_(True),
    "numpy.str_": np.str_("s"),
    "numpy.complex64": np.complex64(1),
    "numpy.datetime64": np.datetime64("2026-01-01"),
    "numpy 0-d int array": np.array(3),
    "numpy 0-d float array": np.array(1.5),
    "numpy array": np.array([1.0, 2.0]),
    "deepest list at level 128": nest(126, []),
    "deepest list at level 129": nest(126, [[]]),
    "deepest value at level 128": nest(125, {"z": 1}),
    "deepest value at level 129": nest(126, {"z": 1}),
}

SHAPES: Dict[str, Callable[[Any], Dict[str, Any]]] = {
    "under a key": lambda value: {"k": value},
    "in a list": lambda value: {"k": [value]},
    "in a dict": lambda value: {"k": {"inner": value}},
}


def zeusdb_refuses(metadata: Dict[str, Any]) -> bool:
    """Whether ZeusDB itself refuses a record with this metadata."""
    try:
        result = new_index().add(
            {"ids": ["x"], "vectors": [[0.1] * DIM], "metadatas": [metadata]}
        )
    except (TypeError, ValueError):
        return True
    return bool(list(result.errors))


def store_refuses(metadata: Dict[str, Any]) -> bool:
    """Whether the store refuses this metadata before it adds anything."""
    index = new_index()
    try:
        new_store(index).add_texts(["text"], [metadata], ids=["x"])
    except ValueError as error:
        assert str(error).endswith("This call stored no documents.")
        assert index.get_vector_count() == 0
        return True
    return False


@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("value", list(PARITY.values()), ids=list(PARITY))
def test_adding_refuses_exactly_the_metadata_zeusdb_refuses(
    value: Any, shape: str
) -> None:
    metadata = SHAPES[shape](value)
    assert store_refuses(metadata) == zeusdb_refuses(metadata)


SEARCHES = [
    "similarity_search",
    "similarity_search_with_score",
    "similarity_search_with_relevance_scores",
    "similarity_search_by_vector",
    "max_marginal_relevance_search",
    "max_marginal_relevance_search_by_vector",
]


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("name", SEARCHES)
async def test_searches_pass_on_the_error_zeusdb_raises_for_a_filter(
    name: str, is_async: bool
) -> None:
    store = filled_store()
    query: Any = "query"
    if name.endswith("_by_vector"):
        query = EMBEDDING.embed_query("query")
    search = {"filter": {"k": datetime(2026, 1, 1)}}
    with pytest.raises(TypeError, match="datetime"):
        if is_async:
            await getattr(store, f"a{name}")(query, **search)
        else:
            getattr(store, name)(query, **search)


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "name", ["similarity_search_by_vector", "max_marginal_relevance_search_by_vector"]
)
async def test_searches_by_vector_pass_on_the_error_zeusdb_raises_for_nan(
    name: str, is_async: bool
) -> None:
    store = filled_store()
    with pytest.raises(ValueError):
        if is_async:
            await getattr(store, f"a{name}")([math.nan] * DIM)
        else:
            getattr(store, name)([math.nan] * DIM)


def test_searches_that_find_nothing_return_an_empty_list() -> None:
    store = filled_store()
    assert store.similarity_search("query", k=3, filter={"k": 99}) == []
    assert store.similarity_search_with_score("query", k=3, filter={"other": 1}) == []


def test_get_by_ids_and_delete_convert_ids_with_str() -> None:
    store = new_store()
    store.add_texts(["one"], ids=["1"])
    ids: List[Any] = [1]
    assert [doc.page_content for doc in store.get_by_ids(ids)] == ["one"]
    assert store.delete(ids) is True
    assert store.get_by_ids(["1"]) == []


SPACES: Dict[str, Tuple[List[float], Dict[str, List[float]], List[float]]] = {
    "cosine": (
        [1.0, 0.0],
        {
            "at 0 degrees": [1.0, 0.0],
            "at 60 degrees": [0.5, math.sqrt(3) / 2],
            "at 90 degrees": [0.0, 1.0],
            "at 180 degrees": [-1.0, 0.0],
        },
        [1.0, 0.5, 0.0, 0.0],
    ),
    "dot": (
        [1.0, 0.0],
        {
            "inner product 2": [2.0, 0.0],
            "inner product 1": [1.0, 0.0],
            "inner product 0.5": [0.5, 0.0],
            "inner product 0": [0.0, 1.0],
            "inner product -1": [-1.0, 0.0],
        },
        [1.0, 1.0, 0.5, 0.0, 0.0],
    ),
    "l2": (
        [0.0, 0.0],
        {
            "distance 0": [0.0, 0.0],
            "distance 1": [1.0, 0.0],
            "distance 2": [0.0, 2.0],
            "distance 3": [-3.0, 0.0],
        },
        [1.0, 0.5, 1 / 3, 0.25],
    ),
    "l1": (
        [0.0, 0.0],
        {
            "distance 0": [0.0, 0.0],
            "distance 2": [1.0, 1.0],
            "distance 3": [3.0, 0.0],
            "distance 4": [-2.0, 2.0],
        },
        [1.0, 1 / 3, 0.25, 0.2],
    ),
}


def space_store(space: str) -> Tuple[ZeusDBVectorStore, List[str], List[float]]:
    """Create a store of one metric over vectors at known angles and lengths.

    Returns:
        The store, its ids from the nearest to the farthest from the query,
        and the relevance score of each.
    """
    query, table, expected = SPACES[space]
    store = ZeusDBVectorStore(
        zeusdb_index=new_index(space=space, dim=2),
        embedding=TableEmbeddings({"query": query, **table}),
    )
    store.add_texts(list(table), ids=list(table))
    return store, list(table), expected


@pytest.mark.parametrize("space", list(SPACES))
async def test_relevance_scores_lie_between_0_and_1_in_order_of_distance(
    space: str,
) -> None:
    store, ids, expected = space_store(space)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        found = store.similarity_search_with_relevance_scores("query", k=len(ids))
        afound = await store.asimilarity_search_with_relevance_scores(
            "query", k=len(ids)
        )
    assert not [w for w in caught if "Relevance scores" in str(w.message)]
    for pairs in (found, afound):
        assert [doc.id for doc, _ in pairs] == ids
        scores = [score for _, score in pairs]
        assert scores == pytest.approx(expected, abs=1e-6)
        assert all(0.0 <= score <= 1.0 for score in scores)
        assert scores == sorted(scores, reverse=True)


async def test_score_threshold_keeps_results_at_or_above_it() -> None:
    store, _, _ = space_store("cosine")
    kept = ["at 0 degrees", "at 60 degrees"]
    found = store.similarity_search_with_relevance_scores(
        "query", k=4, score_threshold=0.4
    )
    assert [doc.id for doc, _ in found] == kept
    afound = await store.asimilarity_search_with_relevance_scores(
        "query", k=4, score_threshold=0.4
    )
    assert [doc.id for doc, _ in afound] == kept
    retriever = store.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={"k": 4, "score_threshold": 0.4},
    )
    assert [doc.id for doc in retriever.invoke("query")] == kept
    assert [doc.id for doc in await retriever.ainvoke("query")] == kept


def test_adding_refuses_metadata_that_holds_the_text_key() -> None:
    index = new_index()
    with pytest.raises(ValueError, match="holds the key 'text'"):
        new_store(index).add_texts(["page"], [{"text": "x"}])
    assert index.get_vector_count() == 0


def test_another_text_key_keeps_the_metadata_whole() -> None:
    store = new_store(text_key="body")
    store.add_texts(["page"], [{"text": "x"}], ids=["a"])
    (found,) = store.get_by_ids(["a"])
    assert found.page_content == "page"
    assert found.metadata == {"text": "x"}
    (searched,) = store.similarity_search("page", k=1)
    assert searched.metadata == {"text": "x"}


def test_save_index_returns_true_and_the_index_loads(tmp_path: pathlib.Path) -> None:
    store = new_store()
    store.add_texts(["a", "b"], ids=["a", "b"])
    path = tmp_path / "saved.zdb"
    assert store.save_index(str(path)) is True
    loaded = ZeusDBVectorStore.load_index(str(path), embedding=EMBEDDING)
    assert sorted(str(doc.id) for doc in loaded.get_by_ids(["a", "b"])) == ["a", "b"]


def test_save_index_raises_for_a_folder_that_holds_a_file(
    tmp_path: pathlib.Path,
) -> None:
    folder = tmp_path / "holds_a_file"
    folder.mkdir()
    kept = folder / "notes.txt"
    kept.write_text("mine", encoding="utf-8")
    store = new_store()
    store.add_texts(["a"])
    with pytest.raises(RuntimeError):
        store.save_index(str(folder))
    assert kept.read_text(encoding="utf-8") == "mine"


def test_save_index_raises_for_a_path_that_is_a_file(tmp_path: pathlib.Path) -> None:
    target = tmp_path / "a_file"
    target.write_text("mine", encoding="utf-8")
    store = new_store()
    store.add_texts(["a"])
    with pytest.raises(RuntimeError):
        store.save_index(str(target))
    assert target.read_text(encoding="utf-8") == "mine"
