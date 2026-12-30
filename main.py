
from src.document_loader import load_documents
from src.chunker import chunk_documents
from src.embeddings import get_embedding_model

from src.vector_store import (
    create_vector_store,
    save_vector_store,
    load_vector_store,
    vector_store_exists,
    search_documents
)


DOCUMENTS_DIR = "data/documents"
VECTOR_STORE_DIR = "vector_store"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

TOP_K = 3


def initialize_vector_store():

    print("\nInitializing embedding model...")

    embeddings = get_embedding_model()

    if vector_store_exists(VECTOR_STORE_DIR):

        print("\nLoading existing vector store...")

        vector_store = load_vector_store(
            embeddings=embeddings,
            directory=VECTOR_STORE_DIR
        )

    else:

        print("\nLoading documents...")

        documents = load_documents(DOCUMENTS_DIR)

        if not documents:
            raise RuntimeError("No documents found.")

        print(f"Total documents: {len(documents)}")

        print("\nSplitting documents...")

        chunks = chunk_documents(
            documents=documents,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP
        )

        if not chunks:
            raise RuntimeError("No chunks generated.")

        print(f"Total chunks: {len(chunks)}")

        print("\nGenerating embeddings...")

        vector_store = create_vector_store(
            documents=chunks,
            embeddings=embeddings
        )

        save_vector_store(
            vector_store=vector_store,
            directory=VECTOR_STORE_DIR
        )

    print("\nVector store initialized successfully.")

    print(f"Total vectors: {vector_store.index.ntotal}")

    print(f"Dimensions: {vector_store.index.d}")

    return vector_store


def main():

    try:

        vector_store = initialize_vector_store()

        print("\n" + "=" * 60)
        print("LANGCHAIN VECTOR SEARCH SYSTEM")
        print("=" * 60)

        print("\nType 'exit' to stop.")

        while True:

            query = input("\nYou: ").strip()

            if query.lower() in ["exit", "quit"]:

                print("\nExiting application...")
                break

            if not query:

                print("Please enter a query.")
                continue

            try:

                results = search_documents(
                    vector_store=vector_store,
                    query=query,
                    top_k=TOP_K
                )

                print("\nRetrieved Documents:")

                for index, (document, score) in enumerate(
                    results,
                    start=1
                ):

                    print("\n" + "-" * 60)

                    print(f"Result {index}")

                    print(
                        f"Similarity Score: {score:.4f}"
                    )

                    print("\nContent:")

                    print(document.page_content)

                    print("\nMetadata:")

                    print(document.metadata)

            except Exception as error:

                print(f"Search error: {error}")

    except Exception as error:

        print(f"Initialization error: {error}")


if __name__ == "__main__":
    main()
