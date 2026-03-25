import shutil
import uuid
import zipfile
from pathlib import Path

import chainlit as cl
from chainlit.types import ThreadDict

from rag import *

@cl.on_chat_resume
async def on_chat_resume(thread: ThreadDict):
    # Re-hydrate session state when a user resumes/reconnects to an existing thread.
    resumed_chat_id = str(thread.get("id"))
    resumed_repo_path = Path("./repos") / resumed_chat_id

    cl.user_session.set("chat_id", resumed_chat_id)
    if resumed_repo_path.exists() and resumed_repo_path.is_dir():
        cl.user_session.set("repo_path", str(resumed_repo_path))
        cl.user_session.set("upload_completed", True)
    else:
        cl.user_session.set("repo_path", None)
        cl.user_session.set("upload_completed", False)
    cl.user_session.set("chat_start_in_progress", False)
    cl.user_session.set("upload_prompt_shown", False)

vectorstore = VectorStore()
generator = OllamaGenerator() # Switch to GeminiGenerator() to use Google Gemini models instead.


def _get_chat_id() -> str:
    """Return a stable chat/session identifier for folder scoping."""
    chat_id = cl.user_session.get("id") or cl.user_session.get("thread_id")
    if not chat_id:
        chat_id = str(uuid.uuid4())
    cl.user_session.set("chat_id", str(chat_id))
    return str(chat_id)


def _extract_uploaded_zip(zip_path: str, chat_id: str) -> Path:
    """Extract uploaded zip file into ./repos/[chat_id]."""
    repos_root = Path("./repos")
    destination = repos_root / chat_id

    repos_root.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(destination)

    return destination

@cl.on_chat_start
async def on_chat_start():
    if cl.user_session.get("chat_start_in_progress", False):
        return

    cl.user_session.set("chat_start_in_progress", True)
    chat_id = _get_chat_id()
    existing_repo_path = Path("./repos") / chat_id

    try:
        # If this chat already has uploaded content, do not ask for zip again.
        if existing_repo_path.exists() and existing_repo_path.is_dir():
            cl.user_session.set("repo_path", str(existing_repo_path))
            cl.user_session.set("upload_completed", True)
            if not cl.user_session.get("repo_ready_notice_sent", False):
                await cl.Message(
                    content=(
                        "Welcome back. Existing codebase found for this chat.\n\n"
                        "You can continue asking questions without uploading the zip again."
                    )
                ).send()
                cl.user_session.set("repo_ready_notice_sent", True)
            return

        # Prevent duplicate upload prompts caused by reconnect/reload overlap.
        if cl.user_session.get("upload_prompt_shown", False):
            return

        cl.user_session.set("upload_prompt_shown", True)
        files = await cl.AskFileMessage(
            content="Upload a .zip file containing your codebase to start this chat.",
            accept=["application/zip", ".zip"],
            max_files=1,
        ).send()

        if not files:
            cl.user_session.set("upload_prompt_shown", False)
            await cl.Message(content="No file uploaded yet. Please upload a .zip file to continue.").send()
            return

        uploaded_file = files[0]

        if not uploaded_file.path.lower().endswith(".zip"):
            cl.user_session.set("upload_prompt_shown", False)
            await cl.Message(content="Invalid file type. Please upload a .zip file.").send()
            return

        destination = _extract_uploaded_zip(uploaded_file.path, chat_id)
        cl.user_session.set("repo_path", str(destination))

        chunks = await cl.make_async(chunk_with_langchain)(str(destination))
        embedded_chunks = await cl.make_async(generator.embed_chunks)(chunks)
        await cl.make_async(vectorstore.store_embeddings)(embedded_chunks, chat_id)

        cl.user_session.set("upload_completed", True)
        cl.user_session.set("repo_ready_notice_sent", True)
        await cl.Message(
            content=(
                f"Codebase uploaded successfully.\n\n"
                f"You can now ask questions about your codebase, and I'll do my best to answer them based on the content you uploaded."
            )
        ).send()
    except zipfile.BadZipFile:
        cl.user_session.set("upload_prompt_shown", False)
        await cl.Message(content="The uploaded file is not a valid zip archive.").send()
    except Exception as exc:
        cl.user_session.set("upload_prompt_shown", False)
        await cl.Message(content=f"Failed to process zip upload: {exc}").send()
    finally:
        cl.user_session.set("chat_start_in_progress", False)

@cl.on_message
async def main(message: cl.Message):
    chat_id = cl.user_session.get("chat_id", "unknown")
    repo_path = cl.user_session.get("repo_path", "not uploaded")

    if not repo_path or repo_path == "not uploaded":
        await cl.Message(
            content="No codebase is linked to this chat yet. Please start a new chat and upload a .zip file."
        ).send()
        return

    query = message.content
    query_embedding = await cl.make_async(generator.embed_query)(query)
    context = await cl.make_async(vectorstore.generate_context)(query_embedding, chat_id)
    answer = await cl.make_async(generator.generate_answer)(query, context)

    await cl.Message(content=answer).send()