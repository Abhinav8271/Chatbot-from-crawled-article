import json
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from ollama import Client

# -----------------------------
# 1. SETUP
# -----------------------------
# Initialize ChromaDB client
chroma_client = chromadb.Client()
collection = chroma_client.get_or_create_collection(name="articles_demo")

# Connect to Ollama server
ollama_client = Client(host="http://localhost:11434")

# LangChain splitter: chunk text internally
splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
)

# -----------------------------
# 2. INGEST JSONL (CHUNKING IS INTERNAL)
# -----------------------------
with open("articles.jsonl", "r", encoding="utf-8") as f:
    for article_index, line in enumerate(f):
        article = json.loads(line)
        content = article["content"]
        title = article["title"]

        # Split content into chunks
        chunks = splitter.split_text(content)

        # Embed each chunk and store in ChromaDB
        for chunk_index, chunk in enumerate(chunks):
            response = ollama_client.embed(
                model="nomic-embed-text",
                input=f"search_document: {chunk}"
            )

            collection.add(
                ids=[f"article_{article_index}_chunk_{chunk_index}"],
                embeddings=[response["embeddings"][0]],
                documents=[chunk],
                metadatas=[{
                    "title": title,
                    "article_id": article_index,
                    "chunk_id": chunk_index
                }]
            )

print("Database built successfully!")

# -----------------------------
# 3. INTERACTIVE QUERY LOOP
# -----------------------------
while True:
    query = input("\nAsk a question (type 'exit' to quit): ")
    if query.lower() == "exit":
        break

    # Generate embedding for the query
    query_embed = ollama_client.embed(
        model="nomic-embed-text",
        input=f"query: {query}"
    )["embeddings"][0]

    # Retrieve the most relevant chunk
    results = collection.query(
        query_embeddings=[query_embed],
        n_results=1
    )

    # Display result
    print(f"\nQuestion: {query}")
    print(f"\nTitle: {results['metadatas'][0][0]['title']}")
    print(results["documents"][0][0])
