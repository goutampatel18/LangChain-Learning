
from pathlib import Path

from langchain_community.document_loaders import (
    PyMuPDFLoader,
    TextLoader,
    CSVLoader,
    Docx2txtLoader
)


def load_document(file_path: str):

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(file_path)

    extension = path.suffix.lower()

    if extension == ".pdf":
        loader = PyMuPDFLoader(str(path))

    elif extension == ".txt":
        loader = TextLoader(
            str(path),
            encoding="utf-8"
        )

    elif extension == ".csv":
        loader = CSVLoader(
            file_path=str(path),
            encoding="utf-8"
        )

    elif extension == ".docx":
        loader = Docx2txtLoader(str(path))

    else:
        raise ValueError(
            f"Unsupported file type: {extension}"
        )

    documents = loader.load()

    return [
        doc for doc in documents
        if doc.page_content.strip()
    ]


def load_documents(directory: str):

    directory_path = Path(directory)

    if not directory_path.is_dir():
        raise FileNotFoundError(directory)

    all_documents = []

    supported_extensions = {
        ".pdf", ".txt", ".csv", ".docx"
    }

    for file_path in sorted(directory_path.rglob("*")):

        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in supported_extensions:
            continue

        try:

            documents = load_document(str(file_path))

            all_documents.extend(documents)

            print(
                f"Loaded {file_path.name}: "
                f"{len(documents)} documents"
            )

        except Exception as error:

            print(
                f"Failed to load {file_path.name}: {error}"
            )

    return all_documents
