from ollama import Client
import json
import chromadb

# -----------------------------
# SETUP
# -----------------------------
client = chromadb.Client()
remote_client = Client(host="http://localhost:11434")
collection = client.get_or_create_collection(name="articles_demo")


def chunk_text(text, chunk_size=200, overlap=50):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap

    return chunks


# -----------------------------
# INGEST + SHOW CHUNKS
# -----------------------------
print("Reading articles.jsonl and generating embeddings...\n")

with open("articles.jsonl", "r", encoding="utf-8") as f:
    for article_index, line in enumerate(f):
        article = json.loads(line)
        title = article["title"]
        content = article["content"]

        chunks = chunk_text(content)

        print(f"Article {article_index} split into {len(chunks)} chunks:")
        for i, chunk in enumerate(chunks):
            print(f"Chunk {i}: '{chunk}'")

        print("\nEmbedding chunks...\n")

        for chunk_index, chunk in enumerate(chunks):
            response = remote_client.embed(
                model="nomic-embed-text",
                input=f"search_document: {chunk}"
            )

            embedding = response["embeddings"][0]

            collection.add(
                ids=[f"article_{article_index}_chunk_{chunk_index}"],
                embeddings=[embedding],
                documents=[chunk],
                metadatas=[{
                    "title": title,
                    "article_id": article_index,
                    "chunk_id": chunk_index
                }],
            )

print("Database built successfully!\n")

# -----------------------------
# QUERY
# -----------------------------
query = "gold price drops or increases ?"

query_embed = remote_client.embed(
    model="nomic-embed-text",
    input=f"query: {query}"
)["embeddings"][0]

results = collection.query(
    query_embeddings=[query_embed],
    n_results=1
)

# -----------------------------
# OUTPUT (LIKE YOUR EXAMPLE)
# -----------------------------
print(f"Question: {query}")
print("\nCombined Context:")
print(results["documents"][0][0])
