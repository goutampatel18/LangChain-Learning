
from pathlib import Path
from operator import itemgetter

from langchain_core.runnables import (
    RunnablePassthrough,
    RunnableLambda
)

from langchain_core.runnables import (
    RunnablePassthrough
)

from langchain_core.output_parsers import (
    StrOutputParser
)


def format_documents(documents):

    if not documents:

        return "No relevant documents were retrieved."

    formatted_documents = []

    for index, document in enumerate(
        documents,
        start=1
    ):

        metadata = document.metadata

        source = Path(
            str(metadata.get("source", "Unknown"))
        ).name

        page = metadata.get("page")

        # PyMuPDFLoader uses zero-based page indexes.
        if isinstance(page, int):
            page = page + 1

        elif page is None:
            page = "Unknown"

        formatted_document = (
            f"[Source S{index}]\n"
            f"Document: {source}\n"
            f"Page: {page}\n"
            f"Content:\n{document.page_content}"
        )

        formatted_documents.append(
            formatted_document
        )

    return "\n\n".join(formatted_documents)


def create_rag_chain(
    retriever,
    prompt,
    llm
):

    rag_chain = (
        {
            "context": retriever | format_documents,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain



def create_detailed_rag_chain(
    retriever,
    prompt,
    llm
):

    generation_chain = (
        prompt
        | llm
        | StrOutputParser()
    )

    rag_chain = (
        {
            "question": RunnablePassthrough()
        }

        | RunnablePassthrough.assign(
            documents=(
                itemgetter("question")
                | retriever
            )
        )

        | RunnablePassthrough.assign(
            context=(
                itemgetter("documents")
                | RunnableLambda(format_documents)
            )
        )

        | RunnablePassthrough.assign(
            answer=generation_chain
        )
    )

    return rag_chain
