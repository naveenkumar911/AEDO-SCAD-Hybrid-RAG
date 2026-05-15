import chromadb
from chromadb.config import Settings
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
from dotenv import load_dotenv
import os

load_dotenv()

class VectorDB:
    _instance = None
    _client = None

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super(VectorDB, cls).__new__(cls)
        return cls._instance

    def __init__(self, db_path=None):
        if not hasattr(self, 'initialized'):
            self.db_path = db_path or os.getenv("VECTOR_DB_PATH", os.path.join("data", "chroma_db"))
            os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
            if not VectorDB._client:
                VectorDB._client = chromadb.PersistentClient(path=self.db_path)
            self.client = VectorDB._client
            self.embeddings = NVIDIAEmbeddings(model="nvidia/nv-embedqa-e5-v5")
            self.collection = self.client.get_or_create_collection(
                name="knowledge_base",
                metadata={"hnsw:space": "cosine"}
            )
            self.initialized = True

    def add_chunks(self, chunks):
        """
        Adds list of chunks to the vector database.
        Each chunk is a dict with: document_id, page_number, chunk_id, text.
        """
        ids = [c["chunk_id"] for c in chunks]
        texts = [c["text"] for c in chunks]
        metadatas = [
            {
                "document_id": c["document_id"],
                "page_number": c["page_number"]
            } 
            for c in chunks
        ]
        
        # NVIDIA embeddings are used transparently if we pass the embedding function to Chroma
        # But here we just generate them manually to be explicit or use Chroma's native embedding integration
        embeddings = self.embeddings.embed_documents(texts)
        
        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas
        )

    def search(self, query, k=5):
        """Searches the vector database for similar chunks."""
        query_embedding = self.embeddings.embed_query(query)
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k
        )
        
        formatted_results = []
        if results["documents"]:
            for i in range(len(results["documents"][0])):
                formatted_results.append({
                    "id": results["ids"][0][i],
                    "text": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "distance": results["distances"][0][i]
                })
        return formatted_results

    def reset(self):
        """Resets the collection."""
        self.client.delete_collection("knowledge_base")
        self.collection = self.client.get_or_create_collection("knowledge_base")

if __name__ == "__main__":
    db = VectorDB()
    print("VectorDB initialized.")
