import sys
import hashlib
from pathlib import Path

from langchain_community.document_loaders import (
    PyMuPDFLoader,
    TextLoader
)
from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.search import RAGSearch

from .models import Conversation, ChatMessage
from django.db import transaction

rag_search = None


def get_rag_search():
    global rag_search

    if rag_search is None:
        rag_search = RAGSearch()

    return rag_search


def ask_question(question):
    rag = get_rag_search()
    return rag.search_and_summarize(question)


def calculate_file_hash(file_path):
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def document_exists_by_hash(content_hash):
    rag = get_rag_search()

    return any(
        metadata.get("content_hash") == content_hash
        for metadata in rag.vectorstore.metadata
    )


def add_document(file_path, content_hash):
    file_path = Path(file_path).resolve()

    if file_path.suffix.lower() == ".pdf":
        loader = PyMuPDFLoader(str(file_path))

    elif file_path.suffix.lower() == ".txt":
        loader = TextLoader(str(file_path))

    else:
        raise ValueError("Only PDF and TXT files are supported")

    documents = loader.load()

    if not documents:
        raise ValueError("No content found in the uploaded document")

    uploaded_at = datetime.now(timezone.utc).isoformat()
    file_size = file_path.stat().st_size

    for document in documents:
        document.metadata["content_hash"] = content_hash
        document.metadata["uploaded_at"] = uploaded_at
        document.metadata["file_size"] = file_size

    rag = get_rag_search()

    return rag.vectorstore.build_from_documents(documents)

def add_youtube_video(url):
    rag = get_rag_search()

    return rag.add_youtube_video(url)


def create_conversation():
    return Conversation.objects.create()


def save_message(conversation, role, content, sources=None):
    with transaction.atomic():
        message = ChatMessage.objects.create(
            conversation=conversation,
            role=role,
            content=content,
            sources=sources or []
        )

        conversation.save(update_fields=["updated_at"])

    return message


def get_conversation_history(conversation_id):
    conversation = Conversation.objects.get(id=conversation_id)

    messages = conversation.messages.all()

    return {
        "id": conversation.id,
        "title": conversation.title,
        "messages": [
            {
                "id": message.id,
                "role": message.role,
                "content": message.content,
                "sources": message.sources,
                "created_at": message.created_at.isoformat()
            }
            for message in messages
        ]
    }