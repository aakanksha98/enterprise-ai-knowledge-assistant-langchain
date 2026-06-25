from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


@dataclass(frozen=True)
class TextSection:
    text: str
    file_name: str
    page: int | None = None


@dataclass(frozen=True)
class TextChunk:
    text: str
    file_name: str
    page: int | None
    chunk_index: int


def chunk_sections(sections: list[TextSection], chunk_size: int = 1200, overlap: int = 200) -> list[TextChunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
    )
    documents = splitter.split_documents(_sections_to_documents(sections))

    return [
        TextChunk(
            text=document.page_content,
            file_name=str(document.metadata["file_name"]),
            page=document.metadata.get("page"),
            chunk_index=chunk_index,
        )
        for chunk_index, document in enumerate(documents)
    ]


def _sections_to_documents(sections: list[TextSection]) -> list[Document]:
    documents: list[Document] = []

    for section in sections:
        text = " ".join(section.text.split())
        if not text:
            continue

        documents.append(
            Document(
                page_content=text,
                metadata={
                    "file_name": section.file_name,
                    "page": section.page,
                },
            )
        )

    return documents
