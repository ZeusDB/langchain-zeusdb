"""Unit tests of ZeusDBVectorStore over stand-ins for a ZeusDB index."""

import math
import numbers
import uuid
from datetime import date
from typing import Any, Callable, Dict, List, Optional

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings

from langchain_zeusdb.vectorstores import ZeusDBVectorStore

EMBEDDING = DeterministicFakeEmbedding(size=3)


class StandInResult:
    """A stand-in for the result of a ZeusDB add."""

    def __init__(self, inserted: int, errors: List[str]) -> None:
        self.total_inserted = inserted
        self.total_errors = len(errors)
        self.errors = errors

    def is_success(self) -> bool:
        return not self.errors


class StandInIndex:
    """A stand-in for a ZeusDB index that records each add."""

    def __init__(
        self, space: str = "cosine", fail: str = "", result: Any = None
    ) -> None:
        self.space = space
        self.fail = fail
        self.result = result
        self.added: List[Dict[str, Any]] = []

    def _call(self, name: str) -> None:
        if self.fail == name:
            raise RuntimeError(f"{name} failed in the stand-in")

    def add(self, batch: Dict[str, Any], overwrite: Any = True) -> Any:
        self._call("add")
        self.added.append(batch)
        return self.result

    def search(self, **_: Any) -> List[Dict[str, Any]]:
        self._call("search")
        return []

    def get_records(self, ids: Any, return_vector: bool = False) -> List[Any]:
        self._call("get_records")
        return []

    def list(self, number: int = 10) -> List[Any]:
        self._call("list")
        return []

    def get_vector_count(self) -> int:
        return 5

    def save(self, path: str) -> None:
        self._call("save")


class FailingEmbeddings(Embeddings):
    """Embeddings that raise on every call."""

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        raise RuntimeError("the embedding model is unavailable")

    def embed_query(self, text: str) -> List[float]:
        raise RuntimeError("the embedding model is unavailable")


class Rounded:
    """A number that a float holds only rounded."""

    def __float__(self) -> float:
        return 0.1

    def __eq__(self, other: object) -> bool:
        return False

    __hash__ = object.__hash__


numbers.Real.register(Rounded)


def store_over(index: Any, embedding: Optional[Embeddings] = None) -> ZeusDBVectorStore:
    """Create a store over a stand-in index."""
    return ZeusDBVectorStore(zeusdb_index=index, embedding=embedding or EMBEDDING)


def score_fn(space: str) -> Callable[[float], float]:
    """Return the relevance score function a store chooses for a metric."""
    return store_over(StandInIndex(space=space))._select_relevance_score_fn()


def nest(depth: int, leaf: Any) -> Any:
    """Wrap a value in lists, depth times."""
    value = leaf
    for _ in range(depth):
        value = [value]
    return value


@pytest.mark.parametrize("space", ["cosine", "dot", "l2", "l1"])
def test_relevance_scores_lie_between_0_and_1_and_never_rise_with_distance(
    space: str,
) -> None:
    score = score_fn(space)
    distances = [-2.0, -1.0, -0.5, 0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 10.0, 1e6]
    scores = [score(distance) for distance in [*distances, math.inf]]
    assert all(0.0 <= value <= 1.0 for value in scores)
    assert scores == sorted(scores, reverse=True)


@pytest.mark.parametrize(
    ("space", "distance", "expected"),
    [
        ("cosine", 0.0, 1.0),
        ("cosine", 0.25, 0.75),
        ("cosine", 1.0, 0.0),
        ("cosine", 2.0, 0.0),
        ("dot", -1.0, 1.0),
        ("dot", 0.0, 1.0),
        ("dot", 0.5, 0.5),
        ("dot", 1.0, 0.0),
        ("dot", 3.0, 0.0),
        ("l2", 0.0, 1.0),
        ("l2", 1.0, 0.5),
        ("l2", 3.0, 0.25),
        ("l1", 0.0, 1.0),
        ("l1", 1.0, 0.5),
        ("l1", 4.0, 0.2),
    ],
)
def test_relevance_score_of_each_distance(
    space: str, distance: float, expected: float
) -> None:
    assert score_fn(space)(distance) == pytest.approx(expected)


@pytest.mark.parametrize("distance", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("space", ["cosine", "dot", "l2", "l1"])
def test_a_distance_that_is_not_finite_scores_0(space: str, distance: float) -> None:
    assert score_fn(space)(distance) == 0.0


def test_a_metric_zeusdb_does_not_offer_raises() -> None:
    with pytest.raises(ValueError, match="'hamming'"):
        score_fn("hamming")


def test_an_index_that_reports_no_metric_scores_as_cosine() -> None:
    score = store_over(object())._select_relevance_score_fn()
    assert score(0.25) == pytest.approx(0.75)
    assert score(2.0) == 0.0


@pytest.mark.parametrize(
    "name",
    [
        "similarity_search",
        "similarity_search_with_score",
        "similarity_search_with_relevance_scores",
        "max_marginal_relevance_search",
    ],
)
def test_searches_pass_on_the_index_error(name: str) -> None:
    store = store_over(StandInIndex(fail="search"))
    with pytest.raises(RuntimeError, match="search failed in the stand-in"):
        getattr(store, name)("query")


@pytest.mark.parametrize(
    "name", ["similarity_search_by_vector", "max_marginal_relevance_search_by_vector"]
)
def test_searches_by_vector_pass_on_the_index_error(name: str) -> None:
    store = store_over(StandInIndex(fail="search"))
    with pytest.raises(RuntimeError, match="search failed in the stand-in"):
        getattr(store, name)([0.1, 0.2, 0.3])


def test_similarity_search_passes_on_an_error_while_it_widens_the_search() -> None:
    store = store_over(StandInIndex(fail="list"))
    with pytest.raises(RuntimeError, match="list failed in the stand-in"):
        store.similarity_search("query", k=2)


def test_get_by_ids_passes_on_the_index_error() -> None:
    store = store_over(StandInIndex(fail="get_records"))
    with pytest.raises(RuntimeError, match="get_records failed in the stand-in"):
        store.get_by_ids(["a"])


def test_save_index_passes_on_the_index_error() -> None:
    store = store_over(StandInIndex(fail="save"))
    with pytest.raises(RuntimeError, match="save failed in the stand-in"):
        store.save_index("index.zdb")


def test_save_index_returns_true_once_the_index_is_saved() -> None:
    assert store_over(StandInIndex()).save_index("index.zdb") is True


def test_adding_states_what_zeusdb_stored_and_quotes_its_reasons() -> None:
    reasons = ["Vector b: the first reason", "Vector c: the second reason"]
    index = StandInIndex(result=StandInResult(1, reasons))
    with pytest.raises(ValueError) as caught:
        store_over(index).add_texts(["a", "b", "c"], ids=["a", "b", "c"])
    assert str(caught.value) == (
        "ZeusDB stored 1 of 3 documents and refused 2.\n"
        "Vector b: the first reason\n"
        "Vector c: the second reason"
    )


def test_adding_returns_the_ids_once_zeusdb_stores_every_document() -> None:
    index = StandInIndex(result=StandInResult(2, []))
    assert store_over(index).add_texts(["a", "b"], ids=["a", "b"]) == ["a", "b"]


@pytest.mark.parametrize("way", ["add_texts", "add_documents"])
def test_adding_passes_on_the_embedding_error(way: str) -> None:
    index = StandInIndex()
    store = store_over(index, FailingEmbeddings())
    with pytest.raises(RuntimeError, match="the embedding model is unavailable"):
        if way == "add_texts":
            store.add_texts(["a"])
        else:
            store.add_documents([Document(page_content="a")])
    assert index.added == []


def test_the_message_for_a_date_in_metadata_reads_in_full() -> None:
    index = StandInIndex()
    with pytest.raises(ValueError) as caught:
        store_over(index).add_texts(
            ["Release notes"],
            metadatas=[{"released": date(2025, 8, 22)}],
            ids=["notes"],
        )
    assert str(caught.value) == (
        "The metadata of document 0, id 'notes', holds a value of type date at "
        "key 'released'. A metadata value is None, a bool, an int, a float, a "
        "str, a list or a dict. This call stored no documents."
    )
    assert index.added == []


@pytest.mark.parametrize(
    ("metadata", "held"),
    [
        ({"k": [1, (2, 3)]}, "holds a value of type tuple at key 'k', item 1."),
        ({"k": {"a": {1, 2}}}, "holds a value of type set at key 'k', key 'a'."),
        (
            {"k": 2**63},
            "holds an int outside the range from -2**63 to 2**63 - 1 at key 'k'.",
        ),
        ({"k": math.nan}, "holds a float that is not finite at key 'k'."),
        (
            {"k": Rounded()},
            "holds a value of type Rounded that a float holds only rounded at key 'k'.",
        ),
        ({"k": "a\ud800"}, "holds a str with a lone surrogate at key 'k'."),
        ({1: "a"}, "holds a key of type int."),
        ({"k": {"a\ud800": 1}}, "holds a key with a lone surrogate at key 'k'."),
        (
            {"k": nest(127, [])},
            "holds lists and dicts nested deeper than 128 levels at key 'k'.",
        ),
    ],
)
def test_adding_names_the_document_the_place_and_the_value(
    metadata: Dict[Any, Any], held: str
) -> None:
    index = StandInIndex()
    with pytest.raises(ValueError) as caught:
        store_over(index).add_texts(["kept", "refused"], [{}, metadata], ids=["a", "b"])
    message = str(caught.value)
    assert message.startswith(f"The metadata of document 1, id 'b', {held}")
    assert message.endswith("This call stored no documents.")
    assert index.added == []


def test_adding_raises_for_metadata_that_is_not_a_dict() -> None:
    index = StandInIndex()
    metadatas: List[Any] = [["k", "v"]]
    with pytest.raises(ValueError) as caught:
        store_over(index).add_texts(["a"], metadatas, ids=["a"])
    assert str(caught.value) == (
        "The metadata of document 0, id 'a', is of type list. Metadata is a dict. "
        "This call stored no documents."
    )
    assert index.added == []


def test_adding_refuses_metadata_that_holds_the_text_key() -> None:
    index = StandInIndex()
    with pytest.raises(ValueError) as caught:
        store_over(index).add_texts(["a"], [{"text": "x"}], ids=["a"])
    assert str(caught.value) == (
        "The metadata of document 0, id 'a', holds the key 'text', which this "
        "store keeps the page content under. Rename that key, or create the "
        "store with another text_key. This call stored no documents."
    )
    assert index.added == []


def test_adding_refuses_two_documents_that_share_an_id() -> None:
    index = StandInIndex()
    with pytest.raises(ValueError) as caught:
        store_over(index).add_texts(["a", "b", "c"], ids=["x", "y", "x"])
    assert str(caught.value) == (
        "Documents 0 and 2 share the id 'x'. Each document in one call needs its "
        "own id. This call stored no documents."
    )
    assert index.added == []


def test_adding_converts_ids_with_str_and_gives_a_missing_id_a_uuid() -> None:
    index = StandInIndex()
    ids: List[Any] = [1, None, uuid.UUID(int=7)]
    returned = store_over(index).add_texts(["a", "b", "c"], ids=ids)
    (batch,) = index.added
    assert batch["ids"] == returned
    assert returned[0] == "1"
    assert returned[2] == "00000000-0000-0000-0000-000000000007"
    assert str(uuid.UUID(returned[1])) == returned[1]


def test_add_documents_takes_each_document_id_where_no_ids_are_given() -> None:
    index = StandInIndex()
    documents = [Document(page_content="a", id="own"), Document(page_content="b")]
    returned = store_over(index).add_documents(documents)
    assert returned[0] == "own"
    assert str(uuid.UUID(returned[1])) == returned[1]
    assert [doc.id for doc in documents] == ["own", None]
