
from src.document_loader import load_documents
from src.chunker import chunk_documents


DOCUMENTS_DIR = "data/documents"


def main():

    print("\nLoading documents...")

    documents = load_documents(DOCUMENTS_DIR)

    if not documents:
        print("No documents found.")
        return

    print(f"\nTotal documents: {len(documents)}")

    print("\nSplitting documents...")

    chunks = chunk_documents(
        documents=documents,
        chunk_size=1000,
        chunk_overlap=150
    )

    print(f"Total chunks: {len(chunks)}")

    print("\n" + "=" * 60)
    print("SAMPLE CHUNKS")
    print("=" * 60)

    for index, chunk in enumerate(chunks[:3], start=1):

        print(f"\nChunk {index}")

        print("\nContent:")
        print(chunk.page_content)

        print("\nMetadata:")
        print(chunk.metadata)

        print("\n" + "-" * 60)


if __name__ == "__main__":
    main()
