
from main import initialize_vector_store

from src.retriever import get_retriever
from src.prompt import get_rag_prompt
from src.generator import get_llm

from src.rag_chain import (
    create_detailed_rag_chain
)


def main():

    vector_store = initialize_vector_store()

    retriever = get_retriever(
        vector_store=vector_store,
        search_type="similarity",
        top_k=3
    )

    prompt = get_rag_prompt()

    llm = get_llm(
        model_name="mistral:latest",
        temperature=0.2
    )

    rag_chain = create_detailed_rag_chain(
        retriever=retriever,
        prompt=prompt,
        llm=llm
    )

    print("\nDetailed RAG system is ready!")

    while True:

        query = input("\nYou: ").strip()

        if query.lower() in ["exit", "quit"]:
            break

        if not query:
            continue

        result = rag_chain.invoke(query)

        print("\nQuestion:")
        print(result["question"])

        print("\nAnswer:")
        print(result["answer"])

        print("\nRetrieved Documents:")
        print(len(result["documents"]))

        print("\nSources:")

        for index, document in enumerate(
            result["documents"],
            start=1
        ):

            source = document.metadata.get(
                "source",
                "Unknown"
            )

            page = document.metadata.get("page")

            if isinstance(page, int):
                page += 1

            print(f"\nSource S{index}")
            print(f"Document: {source}")
            print(f"Page: {page}")

            print(
                "Preview:",
                document.page_content[:150]
            )


if __name__ == "__main__":
    main()
