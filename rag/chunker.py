import os
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

def chunk_with_langchain(repo_path: str, chunk_size: int = 1500, overlap: int = 100) -> list[dict]:
    """
    Chunk code files in a repository using LangChain's language-specific splitters.
    
    Args:
        repo_path: Path to the repository root
        chunk_size: Size of each chunk in characters
        overlap: Overlap between consecutive chunks
        
    Returns:
        List of dictionaries containing chunk metadata and content
    """
    # Map file extensions to LangChain Language enum
    ext_map = {
        # Web
        ".js":    Language.JS,
        ".jsx":   Language.JS,
        ".ts":    Language.TS,
        ".tsx":   Language.TS,
        ".html":  Language.HTML,

        # Systems / General purpose
        ".py":    Language.PYTHON,
        ".rb":    Language.RUBY,
        ".go":    Language.GO,
        ".java":  Language.JAVA,
        ".kt":    Language.KOTLIN,
        ".kts":   Language.KOTLIN,
        ".cpp":   Language.CPP,
        ".cc":    Language.CPP,
        ".cxx":   Language.CPP,
        ".c":     Language.C,
        ".h":     Language.C,
        ".hpp":   Language.CPP,
        ".cs":    Language.CSHARP,
        ".rs":    Language.RUST,
        ".swift": Language.SWIFT,
        ".scala": Language.SCALA,
        ".sc":    Language.SCALA,

        # Functional
        ".hs":    Language.HASKELL,
        ".ex":    Language.ELIXIR,
        ".exs":   Language.ELIXIR,

        # Scripting
        ".lua":   Language.LUA,
        ".pl":    Language.PERL,

        # Data / Config / Docs
        ".md":    Language.MARKDOWN,
        ".mdx":   Language.MARKDOWN,
        ".tex":   Language.LATEX,
        ".sol":   Language.SOL,
        ".proto": Language.PROTO,
    }

    all_chunks = []
    for root, dirs, files in os.walk(repo_path):
        dirs[:] = [d for d in dirs if not d.startswith('.')]
        for file in files:
            ext = os.path.splitext(file)[1]
            file_path = os.path.join(root, file)
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()

                language = ext_map.get(ext)
                if language:
                    # language-specific splitter with better heuristics for code structure
                    splitter = RecursiveCharacterTextSplitter.from_language(
                        language=language,
                        chunk_size=chunk_size,
                        chunk_overlap=overlap
                    )
                else:
                    splitter = RecursiveCharacterTextSplitter(
                        chunk_size=chunk_size,
                        chunk_overlap=overlap
                    )

                for i, chunk in enumerate(splitter.split_text(content)):
                    all_chunks.append({
                        "path": os.path.relpath(file_path, repo_path),
                        "chunk_index": i,
                        "language": ext,
                        "content": chunk
                    })
            except UnicodeDecodeError:
                pass

    return all_chunks