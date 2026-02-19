
import json
import chromadb
import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from ollama import Client

# 1. Setup ChromaDB
#changed client to persistentclient
client = chromadb.PersistentClient()
collection = client.get_or_create_collection(name="chunking_demo")
ollama_client = Client(host="http://localhost:11434")
counter = 0
if os.path.exists("counter.txt"):
    with open("counter.txt", "r") as f:
        counter = int(f.read())


    


# 3. Split text into chunks using LangChain splitter


# Use LangChain's splitter with custom separator '\n' for paragraph splitting
splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=0,
    separators=['\n']
)

# current_count = collection.count()


# if collection.count() == 0:
with open("articles.jsonl", "r", encoding="utf-8") as f:
    for article_index,line in enumerate(f):
        if article_index <= counter:
            print(f"Skipped line {article_index, counter}")
            continue
        article = json.loads(line)
        content = article["content"]
        title = article["title"]


        chunks = [c.strip() for c in splitter.split_text(content) if c.strip()]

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
        counter += 1
print("Database built successfully!")





# 5. User query: vectorize and retrieve
user_query = "where is soaltee hotel located? "
query_embed = ollama_client.embed(model="nomic-embed-text", input=f"query: {user_query}")["embeddings"][0]
results = collection.query(query_embeddings=[query_embed], n_results=1)

print("Most relevant chunk:")
for doc in results["documents"][0]:
    print(doc)

with open("counter.txt", "w") as f:
    json.dump(counter, f)