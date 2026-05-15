"""Diagnose vector store retrieval."""
import chromadb
from openai import OpenAI
import os
from dotenv import load_dotenv
load_dotenv()

client = chromadb.PersistentClient(path='./data/index')
emb_client = OpenAI(
    base_url=os.environ.get('EMBEDDING_BASE_URL', os.environ.get('BASE_URL')),
    api_key=os.environ.get('EMBEDDING_API_KEY', os.environ.get('API_KEY')),
)

col = client.get_collection('doc_qa')
print(f'Collection count: {col.count()}')

# Check sample metadata
sample = col.get(ids=['chunk_p3_clause_2'], include=['metadatas', 'documents'])
print(f'Sample metadata: {sample["metadatas"]}')
print()

# Create embedding
emb = emb_client.embeddings.create(
    model=os.environ.get('EMBEDDING_MODEL', 'BAAI/bge-m3'),
    input=['键的尺寸公差应符合哪个标准的规定？']
)
query_embedding = emb.data[0].embedding

# Query with embedding
results = col.query(
    query_embeddings=[query_embedding],
    n_results=5,
    include=['distances', 'metadatas', 'documents']
)

print(f'Vector search results: {len(results["ids"][0])} chunks')
for i in range(len(results["ids"][0])):
    cid = results["ids"][0][i]
    dist = results["distances"][0][i]
    meta = results["metadatas"][0][i]
    doc = results["documents"][0][i]
    sim = max(0, 1 - dist)
    print(f'  [{i+1}] {cid}  sim={sim:.4f}  source_page={meta.get("source_page","?")}  type={meta.get("chunk_type","?")}')
    print(f'       doc: {doc[:60]}')
