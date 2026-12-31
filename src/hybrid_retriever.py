
import re

from langchain_community.retrievers import BM25Retriever

from langchain_core.runnables import (
    RunnableParallel,
    RunnableLambda
)


def tokenize(text):

    return re.findall(r"\w+", text.lower())


def get_document_key(document):

    metadata = document.metadata

    return (
        metadata.get("source"),
        metadata.get("page"),
        metadata.get("chunk_index"),
        document.page_content
    )


def reciprocal_rank_fusion(
    ranked_results,
    top_k=5,
    rrf_k=60
):

    scores = {}
    documents = {}

    for result_list in ranked_results.values():

        seen = set()

        for rank, document in enumerate(
            result_list,
            start=1
        ):

            key = get_document_key(document)

            if key in seen:
                continue

            seen.add(key)

            documents[key] = document

            scores[key] = (
                scores.get(key, 0)
                + 1 / (rrf_k + rank)
            )

    ranked_keys = sorted(
        scores,
        key=scores.get,
        reverse=True
    )

    return [
        documents[key]
        for key in ranked_keys[:top_k]
    ]


def create_hybrid_retriever(
    vector_store,
    top_k=5,
    fetch_k=10
):

    # Reuse documents from our existing FAISS store.
    documents = []

    for document_id in (
        vector_store.index_to_docstore_id.values()
    ):

        document = vector_store.docstore.search(
            document_id
        )

        if not isinstance(document, str):
            documents.append(document)

    if not documents:
        raise ValueError("No documents available.")

    dense_retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": fetch_k}
    )

    sparse_retriever = BM25Retriever.from_documents(
        documents,
        preprocess_func=tokenize
    )

    sparse_retriever.k = fetch_k

    parallel_retrieval = RunnableParallel(
        dense=dense_retriever,
        sparse=sparse_retriever
    )

    hybrid_retriever = (
        parallel_retrieval
        | RunnableLambda(
            lambda results: reciprocal_rank_fusion(
                results,
                top_k=top_k
            )
        )
    )

    return hybrid_retriever
