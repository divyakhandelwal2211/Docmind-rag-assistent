from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

def chunk_data(docs: list[Document]) -> list[Document]:
    """
    Split documents into chunks while preserving source/page metadata.
    Uses natural language separators so chunks don't cut mid-sentence.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=120,
        # Prefer breaking at paragraph > sentence > word boundaries
        separators=["\n\n", "\n", ". ", "? ", "! ", " ", ""],
        length_function=len,
        is_separator_regex=False,
    )

    chunks = splitter.split_documents(docs)

    # Tag each chunk with its position for downstream citation
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i
        chunk.page_content = chunk.page_content.strip()

    # Remove degenerate micro-chunks
    chunks = [c for c in chunks if len(c.page_content) > 40]
    return chunks