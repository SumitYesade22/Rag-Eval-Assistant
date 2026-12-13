
import os
import re
import glob

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_classic.storage import LocalFileStore

load_dotenv()

DATA_DIR = "data"
DB_DIR = "chroma_store"
CACHE_DIR = "embedding_cache"


def load_transcripts():

    docs = []

    for path in glob.glob(f"{DATA_DIR}/*.vtt"):

        lines = []

        with open(path, encoding="utf-8") as file:
            for line in file:
                line = line.strip()

                if not line or line == "WEBVTT" or "-->" in line:
                    continue

                lines.append(line)

        text = " ".join(lines)

        match = re.search(r"Session[ _]*(\d+)", path)

        if not match:
            print(f"Skipping file: {path}")
            continue

        session = match.group(1)

        docs.append(
            Document(
                page_content=text,
                metadata={"session": session}
            )
        )

    return docs


def load_store():

    base_embeddings = OpenAIEmbeddings(
        model="text-embedding-3-large"
    )

    store = LocalFileStore(CACHE_DIR)

    embeddings = CacheBackedEmbeddings.from_bytes_store(
        base_embeddings,
        store,
        namespace=base_embeddings.model,
        query_embedding_cache=True
    )
    if os.path.exists(DB_DIR):

        vector_store = Chroma(
            persist_directory=DB_DIR,
            embedding_function=embeddings
        )

        existing_data = vector_store.get(
            include=["metadatas"]
        )

        existing_sessions = {
            str(metadata["session"])
            for metadata in existing_data["metadatas"]
            if metadata and "session" in metadata
        }

        print(f"Existing sessions: {existing_sessions}")

    else:
        vector_store = None
        existing_sessions = set()

    docs = load_transcripts()

    new_docs = [
        doc for doc in docs
        if str(doc.metadata["session"]) not in existing_sessions
    ]

    if not new_docs:
        print("No new sessions found.")
        return vector_store

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
    ).split_documents(new_docs)

    if vector_store is None:

        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=DB_DIR
        )

    else:

        vector_store.add_documents(chunks)

    print(f"New sessions added: {len(new_docs)}")
    print(f"New chunks added: {len(chunks)}")

    return vector_store


def build_retriever():

    return load_store().as_retriever(
        search_kwargs={"k": 5}
    )


if __name__ == "__main__":

    retriever = build_retriever()

    results = retriever.invoke(
        "what is regression testing?"
    )

    for r in results:
        print(
            f"[Session {r.metadata['session']}] "
            f"{r.page_content[:150]}...\n"
        )
