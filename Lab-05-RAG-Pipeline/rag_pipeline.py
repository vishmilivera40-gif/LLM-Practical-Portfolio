
import chromadb

from langchain_ollama import OllamaEmbeddings, ChatOllama

# Initialize ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(
    name="university_documents"
)

# Initialize embedding model
embeddings = OllamaEmbeddings(
    model="qwen3-embedding:0.6b"
)

# Initialize LLM
llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)

print("University RAG Assistant is ready!")

while True:

    question = input("\nAsk a university question (or type exit): ")

    if question.lower() == "exit":
        print("Goodbye!")
        break

    # Convert question into embedding
    query_embedding = embeddings.embed_query(question)

    # Retrieve relevant documents
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3
    )

    documents = results["documents"][0]

    if not documents:
        print("No relevant documents found.")
        continue

    # Prepare context
    context = "\n\n".join(documents)

    # Generate answer
    prompt = f"""
    You are a university knowledge assistant.

    Answer the question using only the context below.

    If the answer is not available in the context,
    say that the information is not available
    in the uploaded documents.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    response = llm.invoke(prompt)

    print("\nAnswer:")
    print(response.content)

    print("\nSources:")

    for metadata in results["metadatas"][0]:
        print("-", metadata["source"])
