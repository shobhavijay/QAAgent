import argparse
import re
import shutil
from pathlib import Path

import pypdf
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings

from . import config


def _strip_vtt_tags(text: str) -> str:
    text = re.sub(r"<\d{2}:\d{2}:\d{2}\.\d+>", "", text)
    text = re.sub(r"<[^>]+>", "", text)
    return text.strip()


def load_vtt(path: Path) -> Document:
    raw = path.read_text(encoding="utf-8", errors="replace")
    seen_last = ""
    clean_lines = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        if line.startswith(("WEBVTT", "Kind:", "Language:")):
            continue
        if re.match(r"^\d{2}:\d{2}:\d{2}\.\d+ -->", line):
            continue
        cleaned = _strip_vtt_tags(line)
        if not cleaned or cleaned == seen_last:
            continue
        clean_lines.append(cleaned)
        seen_last = cleaned
    return Document(
        page_content=" ".join(clean_lines),
        metadata={"source": path.name, "type": "video"},
    )


_REF_PAGE = re.compile(r"^\s*references\s*$", re.IGNORECASE | re.MULTILINE)


def _is_reference_page(text: str) -> bool:
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if not lines:
        return False
    if _REF_PAGE.match(lines[0]):
        return True
    citation_lines = sum(
        1 for l in lines
        if re.match(r"^\[?\d+\]?\s+\w", l) or
           re.match(r"^[A-Z][a-z]+,?\s+[A-Z]", l) or
           re.search(r"arXiv|doi:|https?://|Preprint", l)
    )
    return (citation_lines / len(lines)) > 0.6


def load_papers() -> list[Document]:
    docs = []
    skipped = 0
    pdf_files = list(config.PAPERS_DIR.glob("*.pdf"))
    for pdf_path in pdf_files:
        reader = pypdf.PdfReader(str(pdf_path))
        for page_num, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if not text.strip() or _is_reference_page(text):
                skipped += 1
                continue
            docs.append(Document(
                page_content=text,
                metadata={"source": pdf_path.name, "type": "paper", "page": page_num + 1},
            ))
    print(f"  Loaded {len(pdf_files)} PDFs → {len(docs)} pages ({skipped} skipped)")
    return docs


def load_transcripts() -> list[Document]:
    docs = []
    vtt_files = list(config.TRANSCRIPTS_DIR.glob("*.vtt"))
    for vtt_path in vtt_files:
        docs.append(load_vtt(vtt_path))
    print(f"  Loaded {len(vtt_files)} VTT transcripts → {len(docs)} documents")
    return docs


def ingest(vectorstore_dir: Path = None):
    target = vectorstore_dir or config.VECTORSTORE_DIR
    print("Loading documents...")
    documents = load_papers() + load_transcripts()
    print(f"  Total documents before chunking: {len(documents)}")

    print("Chunking...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(documents)
    print(f"  Total chunks: {len(chunks)}")

    print(f"Embedding with '{config.EMBED_MODEL}' and storing in ChromaDB...")
    embeddings = OllamaEmbeddings(
        model=config.EMBED_MODEL,
        base_url=config.OLLAMA_BASE_URL,
    )
    target.mkdir(parents=True, exist_ok=True)
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=config.COLLECTION_NAME,
        persist_directory=str(target),
    )
    count = vectorstore._collection.count()
    print(f"\nDone. Collection '{config.COLLECTION_NAME}' contains {count} chunks.")


def clean_vectorstore():
    if config.VECTORSTORE_DIR.exists():
        shutil.rmtree(config.VECTORSTORE_DIR)
        print(f"Deleted vectorstore at {config.VECTORSTORE_DIR}")
    else:
        print("Vectorstore does not exist — nothing to clean.")


def main():
    parser = argparse.ArgumentParser(description="Ingest documents into the QAAgent vectorstore")
    parser.add_argument("--clean", action="store_true",
                        help="Delete existing vectorstore before ingesting")
    parser.add_argument("--data-dir", type=Path, default=None,
                        help="Path to folder containing papers/ and transcripts/ subdirectories")
    args = parser.parse_args()

    if args.data_dir:
        config.DATA_DIR        = args.data_dir
        config.PAPERS_DIR      = args.data_dir / "papers"
        config.TRANSCRIPTS_DIR = args.data_dir / "transcripts"

    if args.clean:
        clean_vectorstore()

    ingest()


if __name__ == "__main__":
    main()
