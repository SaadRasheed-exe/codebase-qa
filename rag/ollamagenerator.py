import os, dotenv, time
import ollama

dotenv.load_dotenv()


class OllamaGenerator:
    """Generator class responsible for embeddings and answer generation using Ollama models."""

    def __init__(self, embeddings_model: str = "nomic-embed-text", generation_model: str = "gemma3:1b"):
        self.client = ollama.Client(host=f"{os.getenv('OLLAMA_HOST', 'http://localhost:11434')}")
        self.embeddings_model = embeddings_model
        self.generation_model = generation_model

    def _extract_embeddings(self, response) -> list[list[float]]:
        """Normalize Ollama embed response into a list of vectors."""
        if isinstance(response, dict):
            return response.get("embeddings", [])
        return getattr(response, "embeddings", [])

    def _extract_text(self, response) -> str:
        """Normalize Ollama chat response into text."""
        if isinstance(response, dict):
            return response.get("message", {}).get("content", "").strip()
        message = getattr(response, "message", None)
        if message is None:
            return ""
        return getattr(message, "content", "").strip()


    def embed_chunks(self, chunks: list[dict], batch_size: int = 50) -> list[dict]:
        """
        Embed code chunks using an Ollama embeddings model.
        
        Args:
            chunks: List of chunk dictionaries with content
            batch_size: Number of chunks to process in each batch
            
        Returns:
            List of chunks with embeddings added
        """
        embedded = []

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            contents = [chunk["content"] for chunk in batch]

            for attempt in range(3):  # retry up to 3 times
                try:
                    response = self.client.embed(
                        model=self.embeddings_model,
                        input=contents,
                    )
                    embeddings = self._extract_embeddings(response)
                    for chunk, embedding in zip(batch, embeddings):
                        embedded.append({**chunk, "embedding": embedding})
                    print(f"Embedded batch {i // batch_size + 1} / {len(chunks) // batch_size + 1}")
                    time.sleep(0.5)  # gentle throttle
                    break
                except Exception as e:
                    print(f"Attempt {attempt + 1} failed: {e}")
                    time.sleep(2 ** attempt)  # exponential backoff

        return embedded

    def embed_query(self, query: str) -> list[float]:
        """
        Embed a user query using the same embeddings model.
        
        Args:
            query: User's question
            
        Returns:
            Embedding vector for the query
        """
        response = self.client.embed(
            model=self.embeddings_model,
            input=query,
        )
        embeddings = self._extract_embeddings(response)
        if not embeddings:
            raise RuntimeError("No embedding returned from Ollama for query")
        return embeddings[0]

    def _build_prompt(self,query: str, context: str) -> str:
        """
        Build the final prompt for the LLM.
        
        Args:
            query: User's question
            context: Retrieved code context
            
        Returns:
            Formatted prompt for the LLM
        """
        prompt = f"""You are an expert programming assistant. 
    Use the following code snippets retrieved from a repository to answer the question.
    If the answer cannot be found in the context, say so clearly.

    ## Retrieved Context:
    {context}

    ## Question:
    {query}

    ## Answer:
    """
        return prompt
    
    def generate_answer(self, query: str, context: str) -> str:
        """
        Generate an answer to the user's query based on the retrieved context.
        
        Args:
            query: User's question
            context: Retrieved code context
            
        Returns:
            Generated answer from the LLM
        """
        prompt = self._build_prompt(query, context)

        response = self.client.chat(
            model=self.generation_model,
            messages=[
                {"role": "user", "content": prompt}
            ],
            options={"temperature": 0.2},
        )
        answer = self._extract_text(response)
        if not answer:
            raise RuntimeError("No text returned from Ollama generation")
        return answer