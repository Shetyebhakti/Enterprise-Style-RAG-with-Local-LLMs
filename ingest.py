import os

from langchain_community.document_loaders import (
    TextLoader,
    PDFMinerLoader,
    Docx2txtLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import Chroma

persist_directory = "db"
DOCS_PATH = "doc"


def load_documents(file_paths):
    documents = []

    for file_path in file_paths:
        if file_path.endswith(".pdf"):
            loader = PDFMinerLoader(file_path)

        elif file_path.endswith(".txt"):
            loader = TextLoader(file_path, encoding="utf-8")

        elif file_path.endswith(".docx"):
            loader = Docx2txtLoader(file_path)

        else:
            continue

        documents.extend(loader.load())

    return documents


def main():
    # 1️⃣ Collect supported files
    file_paths = []

    for root, _, files in os.walk(DOCS_PATH):
        for file in files:
            if file.endswith((".pdf", ".txt", ".docx")):
                file_paths.append(os.path.join(root, file))

    print(f"Found {len(file_paths)} files")

    # 2️⃣ Load documents
    documents = load_documents(file_paths)

    # 3️⃣ Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    texts = text_splitter.split_documents(documents)

    # 4️⃣ Create embeddings
    embeddings = SentenceTransformerEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    # 5️⃣ Create / persist single Chroma DB
    db = Chroma.from_documents(
        texts,
        embeddings,
        persist_directory=persist_directory
    )

    db.persist()
    print("Vector DB created successfully")


if __name__ == "__main__":
    main()
