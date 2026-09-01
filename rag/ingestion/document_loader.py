from pathlib import Path

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
)

SUPPORTED_EXTENSIONS = {
    ".txt",
    ".md",
    ".pdf",
}


def load_document(file_path: str):
    """
    Load a single TXT, Markdown, or PDF document.

    Args:
        file_path: Path to the document.

    Returns:
        List of LangChain Document objects.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file type is unsupported.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    extension = path.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {extension}")

    if extension == ".pdf":
        loader = PyPDFLoader(str(path))

    elif extension == ".md":
        loader = TextLoader(
            str(path),
            encoding="utf-8",
        )

    else:
        loader = TextLoader(
            str(path),
            encoding="utf-8",
        )

    return loader.load()


def load_all_documents(
    directory: str = "documents",
):
    """
    Load all supported documents from a directory.

    Supported formats:
        TXT, Markdown, PDF.

    Args:
        directory: Directory containing documents.

    Returns:
        Combined list of LangChain Document objects.
    """

    directory_path = Path(directory)

    if not directory_path.exists():
        raise FileNotFoundError(f"Document directory not found: {directory_path}")

    all_documents = []

    for file_path in directory_path.iterdir():

        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        documents = load_document(str(file_path))

        all_documents.extend(documents)

    return all_documents
