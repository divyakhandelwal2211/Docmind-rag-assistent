from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document


def load_pdf(path: str) -> list[Document]:
    """
    Load a PDF and enrich each page's metadata with
    source filename and 1-based page number.
    """
    loader = PyPDFLoader(path)
    docs = loader.load()

    for i, doc in enumerate(docs):
        doc.metadata.setdefault("source", path)
        doc.metadata["page"] = i + 1          # 1-based, human-friendly
        doc.page_content = doc.page_content.strip()

    # Drop empty pages that add noise
    docs = [d for d in docs if len(d.page_content) > 30]
    return docs