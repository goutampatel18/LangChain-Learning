
from src.document_loader import load_documents
from src.chunker import chunk_documents
from src.embeddings import get_embedding_model

from src.vector_store import (
    create_vector_store,
    save_vector_store,
    load_vector_store,
    vector_store_exists
)

from src.retriever import get_retriever
from src.prompt import get_rag_prompt
from src.generator import get_llm
from src.rag_chain import create_rag_chain


DOCUMENTS_DIR = "data/documents"
VECTOR_STORE_DIR = "vector_store"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

TOP_K = 3

SEARCH_TYPE = "mmr"

MODEL_NAME = "mistral:latest"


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

    print(
        f"\nTotal vectors: "
        f"{vector_store.index.ntotal}"
    )

    print(
        f"Dimensions: "
        f"{vector_store.index.d}"
    )

    return vector_store


def initialize_rag():

    vector_store = initialize_vector_store()

    print("\nInitializing retriever...")

    retriever = get_retriever(
        vector_store=vector_store,
        search_type=SEARCH_TYPE,
        top_k=TOP_K
    )

    print("Initializing prompt...")

    prompt = get_rag_prompt()

    print("Initializing LLM...")

    llm = get_llm(
        model_name=MODEL_NAME,
        temperature=0.2
    )

    print("Creating RAG chain...")

    rag_chain = create_rag_chain(
        retriever=retriever,
        prompt=prompt,
        llm=llm
    )

    print("\nRAG system is ready!")

    return rag_chain


def main():

    try:

        rag_chain = initialize_rag()

        print("\n" + "=" * 60)
        print("          LANGCHAIN RAG SYSTEM")
        print("=" * 60)

        print(f"\nModel: {MODEL_NAME}")
        print(f"Search type: {SEARCH_TYPE}")
        print(f"Top K: {TOP_K}")

        print("\nType 'exit' to stop.")

        while True:

            query = input("\nYou: ").strip()

            if query.lower() in ["exit", "quit"]:

                print("\nExiting RAG system...")
                break

            if not query:

                print("Please enter a question.")
                continue

            try:

                print(
                    "\nAssistant: ",
                    end="",
                    flush=True
                )

                for chunk in rag_chain.stream(query):

                    print(
                        chunk,
                        end="",
                        flush=True
                    )

                print()

            except Exception as error:

                print(f"\nGeneration error: {error}")

    except Exception as error:

        print(f"\nInitialization error: {error}")


if __name__ == "__main__":
    main()
