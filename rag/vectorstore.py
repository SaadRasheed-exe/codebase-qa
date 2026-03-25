import chromadb


class VectorStore:
    
    def __init__(self, path="./chroma_db"):
        self.client = chromadb.PersistentClient(path=path)
    

    def store_embeddings(self, embedded_chunks: list[dict], chat_id: str, batch_size: int = 100):
        """
        Store embedded chunks in ChromaDB vector database.
        
        Args:
            embedded_chunks: List of chunks with embeddings
            chat_id: ID of the chat session
            batch_size: Number of chunks to store per batch
        """
        collection_name = f"repo_chunks_{chat_id}"
        collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}  # cosine similarity for code embeddings
        )
            
        for i in range(0, len(embedded_chunks), batch_size):
            batch = embedded_chunks[i:i + batch_size]

            collection.add(
                ids=       [f"chunk_{i + j}"              for j, c in enumerate(batch)],
                embeddings=[c["embedding"]                for c in batch],
                documents= [c["content"]                  for c in batch],
                metadatas= [{
                    "path":        c["path"],
                    "chunk_index": c.get("chunk_index", 0),
                    "language":    c.get("language", "unknown"),
                } for c in batch],
            )
            print(f"Stored batch {i // batch_size + 1} / {-(-len(embedded_chunks) // batch_size)}")


    def generate_context(self, query_embedding: list[float], chat_id: str, n_results: int = 5):
        """
            Generate context by querying the vector database with the embedded query.
        
        Args:
            query_embedding: Embedded query
            chat_id: ID of the chat session
            n_results: Number of results to return

        Returns:
            Generated context string
        """
        collection_name = f"repo_chunks_{chat_id}"
        collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"]
        )

        context = "\n\n".join(
            f"File: {meta['path']} | chunk: {meta['chunk_index']}\n{doc}"
            for doc, meta in zip(results["documents"][0], results["metadatas"][0])
        )

        return context