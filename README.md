# Codebase QA - AI Code Reviewer (Chainlit + RAG)

This project is an AI-powered code reviewer application that lets users upload a repository as a zip file and then ask questions about the codebase.

The app uses:

- Chainlit as the chat frontend
- A chunking pipeline for source files
- Embedding + vector search for retrieval
- LLM generation for final answers (Ollama by default, Gemini optional)

---

## Features

- Zip-first onboarding per chat session
- Automatic extraction into a chat-scoped directory (`./repos/<chat_id>`)
- Code-aware chunking using language-specific splitters
- Vector storage with ChromaDB (`./chroma_db`)
- Retrieval-augmented responses based on uploaded code
- Support for two model backends:
	- `OllamaGenerator` (default)
	- `GeminiGenerator` (optional)

---

## Architecture Overview

High-level request flow:

1. User starts a chat in Chainlit
2. App asks for a `.zip` codebase upload
3. Zip is extracted to `./repos/<chat_id>`
4. Files are chunked (`rag/chunker.py`)
5. Chunks are embedded (`rag/ollamagenerator.py` or `rag/generator.py`)
6. Embeddings are stored in Chroma (`rag/vectorstore.py`)
7. For each user question:
	 - Question is embedded
	 - Relevant chunks are retrieved
	 - Prompt is built with retrieved context
	 - LLM generates a response

Main entry point:

- `app.py`

Core modules:

- `rag/chunker.py`: code/document chunking
- `rag/vectorstore.py`: ChromaDB persistence and retrieval
- `rag/ollamagenerator.py`: embeddings + generation via Ollama
- `rag/generator.py`: embeddings + generation via Google Gemini
- `rag/dataloader.py`: GitHub zip download helper

---

## Project Structure

```text
.
|-- app.py
|-- chainlit.md
|-- requirements.txt
|-- rag/
|   |-- __init__.py
|   |-- chunker.py
|   |-- vectorstore.py
|   |-- ollamagenerator.py
|   |-- generator.py
|   `-- dataloader.py
|-- repos/
`-- chroma_db/
```

---

## Prerequisites

- Python 3.10+
- pip (or conda)
- For Ollama mode (default):
	- Ollama installed and running locally
	- Required models pulled (examples below)
- For Gemini mode (optional):
	- `GEMINI_API_KEY`

---

## Installation

1. Clone the repository.
2. Create and activate a virtual environment.
3. Install dependencies.

```bash
pip install -r requirements.txt
```

If you use conda:

```bash
conda create -n codebase-qa python=3.11 -y
conda activate codebase-qa
pip install -r requirements.txt
```

---

## Environment Variables

Create a `.env` file in the project root.

### Ollama (default)

```env
OLLAMA_HOST=http://localhost:11434
```

### Gemini (optional)

```env
GEMINI_API_KEY=your_api_key_here
```

Notes:

- `OLLAMA_HOST` defaults to `http://localhost:11434` if not set.
- `dotenv` is loaded by generator modules.

---

## Ollama Setup

Start Ollama and pull the models used by default:

```bash
ollama pull nomic-embed-text
ollama pull gemma3:1b
```

You can change model names in `app.py` by initializing `OllamaGenerator` with custom model IDs.

---

## Run the App

```bash
chainlit run app.py
```

Open the URL shown in the terminal (usually `http://localhost:8000`).

---

## How to Use

1. Start a new chat.
2. Upload a `.zip` file containing a codebase.
3. Wait for indexing to complete.
4. Ask questions such as:
	 - "Review authentication flow and list high-risk issues."
	 - "Where are potential null-reference bugs?"
	 - "Suggest refactors for this service layer."

On each message, the app retrieves relevant chunks and answers using LLM context.

---

## Switching Model Backends

By default, `app.py` uses Ollama:

```python
generator = OllamaGenerator()
```

To use Gemini instead:

```python
generator = GeminiGenerator()
```

Make sure `GEMINI_API_KEY` is configured before using Gemini.

---

## Data and Persistence

- Uploaded codebase per chat: `./repos/<chat_id>`
- Vector DB on disk: `./chroma_db`
- Chroma collection per chat: `repo_chunks_<chat_id>`

This keeps retrieval data isolated by chat session.

---

## Troubleshooting

### 1) Chainlit command not found

Install Chainlit in the active environment:

```bash
pip install chainlit
```

### 2) App asks for zip multiple times

This can happen with reconnect/hot-reload timing. The app includes guards in `on_chat_start` and `on_chat_resume` to reduce duplicate prompts.

### 3) Ollama connection errors

- Ensure Ollama is running
- Verify `OLLAMA_HOST`
- Confirm models are pulled

### 4) Empty or weak answers

- Try a clearer question with file/function context
- Increase retrieved context count in vector retrieval logic
- Confirm indexing completed successfully after upload

### 5) Slow indexing for large repositories

- Use smaller repositories for local testing
- Adjust chunk size/overlap in `rag/chunker.py`
- Consider batching and hardware constraints for embeddings

---

## Development Notes

- Frontend welcome text is in `chainlit.md`.
- Main chat lifecycle handlers are in `app.py`:
	- `@cl.on_chat_start`
	- `@cl.on_chat_resume`
	- `@cl.on_message`

---

## Future Improvements

- Add streaming token responses in chat
- Add code citations and file-level references in answers
- Add multi-repo support in a single chat
- Add test generation and PR-style review reports
- Add configurable retrieval options in UI

