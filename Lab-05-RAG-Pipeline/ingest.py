import os
import fitz
import chromadb

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings

# PDF folder
PDF_FOLDER = "documents"

# Initialize ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(
    name="university_documents"
)

# Initialize embedding model
embeddings = OllamaEmbeddings(
    model="qwen3-embedding:0.6b"
)

# Text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

# Read PDF files
for filename in os.listdir(PDF_FOLDER):

    if filename.endswith(".pdf"):

        pdf_path = os.path.join(PDF_FOLDER, filename)

        print(f"Processing: {filename}")

        doc = fitz.open(pdf_path)

        text = ""

        for page in doc:
            text += page.get_text()

        chunks = text_splitter.split_text(text)

        for i, chunk in enumerate(chunks):

            embedding = embeddings.embed_query(chunk)

            collection.add(
                ids=[f"{filename}_{i}"],
                documents=[chunk],
                embeddings=[embedding],
                metadatas=[{"source": filename}]
            )

        print(f"Successfully processed: {filename}")

print("All PDF documents processed successfully!")
