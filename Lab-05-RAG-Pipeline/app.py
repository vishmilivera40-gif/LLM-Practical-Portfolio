
import streamlit as st
import chromadb
import fitz
import uuid

from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter

st.title("University Knowledge Assistant")

# Initialize ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(
    name="university_documents"
)

# Initialize models
embeddings = OllamaEmbeddings(
    model="qwen3-embedding:0.6b"
)

llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)

# Text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

# PDF upload
st.header("Upload PDF Documents")

uploaded_files = st.file_uploader(
    "Choose PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

if st.button("Upload and Process PDFs"):

    if uploaded_files:

        for uploaded_file in uploaded_files:

            pdf = fitz.open(
                stream=uploaded_file.getvalue(),
                filetype="pdf"
            )

            text = ""

            for page in pdf:
                text += page.get_text()

            chunks = text_splitter.split_text(text)

            for i, chunk in enumerate(chunks):

                embedding = embeddings.embed_query(chunk)

                collection.add(
                    ids=[str(uuid.uuid4())],
                    documents=[chunk],
                    embeddings=[embedding],
                    metadatas=[{
                        "source": uploaded_file.name
                    }]
                )

            st.success(
                f"{uploaded_file.name} uploaded successfully!"
            )

    else:
        st.warning("Please upload PDF files first.")

# Ask questions
st.header("Ask Questions")

question = st.text_input(
    "Enter your university question:"
)

if st.button("Submit Question") and question:

    results = collection.query(
        query_embeddings=[
            embeddings.embed_query(question)
        ],
        n_results=3
    )

    documents = results["documents"][0]

    if documents:

        context = "\n\n".join(documents)

        prompt = f"""
        Answer the question using only the context below.

        If the answer is not available in the documents,
        say that the information is not available.

        Context:
        {context}

        Question:
        {question}
        """

        response = llm.invoke(prompt)

        st.subheader("Answer")
        st.write(response.content)

        st.subheader("Sources")

        for metadata in results["metadatas"][0]:
            st.write(metadata["source"])

    else:
        st.warning("No relevant documents found.")
