import os
import chromadb
from sentence_transformers import SentenceTransformer

# 1. Connect to Persistent Index [cite: 60]
DB_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'chroma_db'))
chroma_client = chromadb.PersistentClient(path=DB_PATH)

# Defensive check to ensure the collection exists
try:
    collection = chroma_client.get_collection(name="optirag_docs")
except Exception as e:
    print("Warning: Collection 'optirag_docs' not found. Ensure ingestion.py has run successfully.")
    collection = None

# 2. Initialize Lightweight Embedding Model (Must match ingestion schema) [cite: 18]
embedder = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

def retrieve_context(query: str, top_k: int = 4):
    """Retrieves the nearest neighbors and their strict metadata for provenance."""
    if not collection:
        return [], []

    # Encode the user query
    query_embedding = embedder.encode([query]).tolist()
    
    # Query ChromaDB ANN index [cite: 32]
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k
    )
    
    contexts = []
    citations = []
    
    # Extract documents and enforce deterministic citations [cite: 24, 61]
    if results and 'documents' in results and results['documents']:
        for i in range(len(results['documents'][0])):
            doc = results['documents'][0][i]
            meta = results['metadatas'][0][i]
            
            contexts.append(doc)
            
            # Append exact provenance [cite: 12]
            citations.append({
                "filename": meta.get("filename"), # e.g., "RBI_Report_2025.pdf" [cite: 26]
                "page_number": meta.get("page_number") # Strictly 1-indexed [cite: 27]
            })
            
    return contexts, citations

if __name__ == "__main__":
    # Red Team Metric Test [cite: 76]
    test_query = "What are the core metrics?"
    print(f"Testing retrieval for: '{test_query}'")
    contexts, citations = retrieve_context(test_query, top_k=2)
    print("\nRetrieved Citations:")
    for citation in citations:
        print(f"- {citation['filename']}, Page {citation['page_number']}")