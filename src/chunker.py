
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)


def chunk_documents(
    documents,
    chunk_size: int = 1000,
    chunk_overlap: int = 150
):

    if chunk_size <= 0:
        raise ValueError(
            "Chunk size must be positive."
        )

    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError(
            "Invalid chunk overlap."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
        length_function=len,
        add_start_index=True
    )

    chunks = splitter.split_documents(documents)

    for index, chunk in enumerate(chunks):

        chunk.metadata["chunk_index"] = index

    return chunks
