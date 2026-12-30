
from pathlib import Path

from langchain_community.vectorstores import FAISS

from langchain_community.vectorstores.utils import (
    DistanceStrategy
)


DISTANCE_STRATEGY = (
    DistanceStrategy.MAX_INNER_PRODUCT
)


def create_vector_store(documents, embeddings):

    if not documents:
        raise ValueError("No documents provided.")

    vector_store = FAISS.from_documents(
        documents=documents,
        embedding=embeddings,
        distance_strategy=DISTANCE_STRATEGY
    )

    return vector_store


def save_vector_store(
    vector_store,
    directory="vector_store"
):

    vector_store.save_local(directory)

    print(f"Vector store saved to: {directory}")


def load_vector_store(
    embeddings,
    directory="vector_store"
):

    directory_path = Path(directory)

    index_path = directory_path / "index.faiss"
    pickle_path = directory_path / "index.pkl"

    if not index_path.exists() or not pickle_path.exists():

        raise FileNotFoundError(
            "Vector store files not found."
        )

    # Only load trusted, locally generated index files.
    vector_store = FAISS.load_local(
        folder_path=directory,
        embeddings=embeddings,
        allow_dangerous_deserialization=True,
        distance_strategy=DISTANCE_STRATEGY
    )

    return vector_store


def vector_store_exists(
    directory="vector_store"
):

    path = Path(directory)

    return (
        (path / "index.faiss").exists()
        and
        (path / "index.pkl").exists()
    )


def search_documents(
    vector_store,
    query,
    top_k=3
):

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    results = vector_store.similarity_search_with_score(
        query=query,
        k=top_k
    )

    return results
