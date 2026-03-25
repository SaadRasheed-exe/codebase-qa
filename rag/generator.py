import os, dotenv, time
from google import genai

dotenv.load_dotenv()


class GeminiGenerator:
    """Generator class responsible for embedding code chunks and generating answers using Google Gemini models."""

    def __init__(self, embeddings_model: str = "gemini-embedding-2-preview", generation_model: str = "gemini-2.5-flash-lite"):
        self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        self.embeddings_model = embeddings_model
        self.generation_model = generation_model


    def embed_chunks(self, chunks: list[dict], batch_size: int = 50) -> list[dict]:
        """
        Embed code chunks using Google Gemini embeddings API.
        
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
                    response = self.client.models.embed_content(
                        model=self.embeddings_model,
                        contents=contents,
                    )
                    for chunk, embedding in zip(batch, response.embeddings):
                        embedded.append({**chunk, "embedding": embedding.values})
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
        response = self.client.models.embed_content(
            model=self.embeddings_model,
            contents=query,
        )
        return response.embeddings[0].values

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

        response = self.client.models.generate_content(
            model=self.generation_model,
            contents=prompt,
            config=genai.types.GenerateContentConfig(
                max_output_tokens=500,
                temperature=0.2,
            )
        )
        return response.text.strip()