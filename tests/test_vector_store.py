import numpy as np
import pytest

from src.vector_store import FaissVectorStore
from src.config import EMBEDDING_MODEL


@pytest.fixture
def store(tmp_path):
    return FaissVectorStore(
        persist_dir=str(tmp_path),
        embedding_model=EMBEDDING_MODEL
    )


def test_add_valid_embeddings(store):
    embeddings = np.random.rand(2, 384).astype("float32")

    metadata = [
        {"source": "test.pdf", "text": "Python is a programming language"},
        {"source": "test.pdf", "text": "Django is a Python framework"}
    ]

    store.add_embeddings(embeddings, metadata)

    assert store.index.ntotal == 2
    assert len(store.metadata) == 2


def test_add_invalid_embedding_dimension(store):
    embeddings = np.random.rand(2, 2).astype("float32")

    metadata = [
        {"source": "test.pdf"},
        {"source": "test.pdf"}
    ]

    with pytest.raises(ValueError):
        store.add_embeddings(embeddings, metadata)


def test_add_mismatched_metadata(store):
    embeddings = np.random.rand(2, 384).astype("float32")

    metadata = [
        {"source": "test.pdf"}
    ]

    with pytest.raises(ValueError):
        store.add_embeddings(embeddings, metadata)


def test_search_valid_query(store):
    embeddings = np.random.rand(2, 384).astype("float32")

    metadata = [
        {"source": "test.pdf", "text": "Python"},
        {"source": "test.pdf", "text": "Django"}
    ]

    store.add_embeddings(embeddings, metadata)

    results = store.search(embeddings[:1], top_k=2)

    assert len(results) == 2
    assert "score" in results[0]
    assert "metadata" in results[0]


def test_search_invalid_top_k(store):
    with pytest.raises(ValueError):
        store.search(np.random.rand(1, 384).astype("float32"), top_k=0)


def test_search_invalid_dimension(store):

    # Add valid embeddings first
    embeddings = np.random.rand(2, 384).astype("float32")

    metadata = [
        {"source": "test.pdf", "text": "Python"},
        {"source": "test.pdf", "text": "Django"}
    ]

    store.add_embeddings(embeddings, metadata)

    # Pass an invalid query dimension
    invalid_query = np.random.rand(1, 2).astype("float32")

    with pytest.raises(ValueError):
        store.search(invalid_query)

def test_delete_document(store):
    embeddings = np.random.rand(3, 384).astype("float32")

    metadata = [
        {"doc_id": "doc1", "source": "a.pdf", "text": "Python"},
        {"doc_id": "doc1", "source": "a.pdf", "text": "Django"},
        {"doc_id": "doc2", "source": "b.pdf", "text": "FastAPI"}
    ]

    store.add_embeddings(embeddings, metadata)

    result = store.delete_document("doc1")

    assert result is True
    assert store.index.ntotal == 1
    assert len(store.metadata) == 1
    assert store.metadata[0]["doc_id"] == "doc2"


def test_delete_nonexistent_document(store):
    embeddings = np.random.rand(1, 384).astype("float32")

    metadata = [
        {"doc_id": "doc1", "source": "a.pdf", "text": "Python"}
    ]

    store.add_embeddings(embeddings, metadata)

    result = store.delete_document("unknown")

    assert result is False
    assert store.index.ntotal == 1
    assert len(store.metadata) == 1


def test_delete_document_persistence(store):
    embeddings = np.random.rand(2, 384).astype("float32")

    metadata = [
        {"doc_id": "doc1", "source": "a.pdf", "text": "Python"},
        {"doc_id": "doc2", "source": "b.pdf", "text": "Django"}
    ]

    store.add_embeddings(embeddings, metadata)

    store.delete_document("doc1")

    # Reload the vector store from disk
    reloaded_store = FaissVectorStore(
        persist_dir=store.persist_dir,
        embedding_model=EMBEDDING_MODEL
    )

    assert reloaded_store.index.ntotal == 1
    assert len(reloaded_store.metadata) == 1
    assert reloaded_store.metadata[0]["doc_id"] == "doc2"


def test_document_exists(store):
    embeddings = np.random.rand(2, 384).astype("float32")

    metadata = [
        {"doc_id": store.generate_document_id("a.pdf"),
         "source": "a.pdf", "text": "Python"},
        {"doc_id": store.generate_document_id("b.pdf"),
         "source": "b.pdf", "text": "Django"}
    ]

    store.add_embeddings(embeddings, metadata)

    assert store.document_exists("a.pdf")
    assert store.document_exists("b.pdf")
    assert not store.document_exists("c.pdf")


def test_list_documents(store):
    embeddings = np.random.rand(3, 384).astype("float32")

    metadata = [
        {"doc_id": "doc1", "source": "a.pdf", "text": "Python"},
        {"doc_id": "doc1", "source": "a.pdf", "text": "Django"},
        {"doc_id": "doc2", "source": "b.pdf", "text": "FastAPI"}
    ]

    store.add_embeddings(embeddings, metadata)

    documents = store.list_documents()

    assert len(documents) == 2

    doc1 = next(doc for doc in documents if doc["doc_id"] == "doc1")

    assert doc1["source"] == "a.pdf"
    assert doc1["chunks"] == 2