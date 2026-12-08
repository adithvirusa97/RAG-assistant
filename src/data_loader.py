import os
from pathlib import Path
from typing import Any,List
from langchain_community.document_loaders import PyMuPDFLoader,TextLoader,CSVLoader

import re
from urllib.parse import urlparse, parse_qs

from langchain_core.documents import Document
from youtube_transcript_api import YouTubeTranscriptApi


def load_all_documents(data_dir: str) -> List[Any]:
    data_path = Path(data_dir).resolve()
    uploads_path = (data_path / "uploads").resolve()

    def is_upload_file(file):
        return uploads_path in file.resolve().parents
    documents = []

    pdf_files = [
        file for file in data_path.glob("**/*.pdf")
        if not is_upload_file(file)
    ]
    print(f"Found {len(pdf_files)} PDF files")

    for file in pdf_files:
        print(f"\nProcessing: {file.name}")

        try:
            loader = PyMuPDFLoader(str(file))
            pages = loader.load()

            documents.extend(pages)

            print(f"Loaded {len(pages)} pages")

        except Exception as e:
            print(f"[ERROR] Failed to load PDF {file}: {e}")

    text_files = [
        file for file in data_path.glob("**/*.txt")
        if not is_upload_file(file)
    ]
    print(f"\nFound {len(text_files)} TXT files")

    for file in text_files:
        print(f"\nProcessing: {file.name}")

        try:
            loader = TextLoader(str(file))
            loaded_docs = loader.load()

            documents.extend(loaded_docs)

            print(f"Loaded {len(loaded_docs)} documents")

        except Exception as e:
            print(f"[ERROR] Failed to load text {file}: {e}")

    csv_files = [
        file for file in data_path.glob("**/*.csv")
        if not is_upload_file(file)
    ]
    print(f"\nFound {len(csv_files)} CSV files")

    for file in csv_files:
        print(f"\nProcessing: {file.name}")

        try:
            loader = CSVLoader(str(file))
            loaded_docs = loader.load()

            documents.extend(loaded_docs)

            print(f"Loaded {len(loaded_docs)} rows")

        except Exception as e:
            print(f"[ERROR] Failed to load CSV {file}: {e}")

    return documents







def extract_youtube_video_id(url_or_id: str) -> str:
    value = url_or_id.strip()

    if re.fullmatch(r"[A-Za-z0-9_-]{11}", value):
        return value

    parsed = urlparse(
        value if "://" in value else f"https://{value}"
    )

    host = parsed.netloc.lower().removeprefix("www.")

    if host == "youtu.be":
        video_id = parsed.path.strip("/").split("/")[0]

    elif host in {"youtube.com", "m.youtube.com"}:
        if parsed.path == "/watch":
            video_id = parse_qs(parsed.query).get("v", [None])[0]
        else:
            parts = parsed.path.strip("/").split("/")
            video_id = (
                parts[1]
                if len(parts) >= 2 and parts[0] in {"shorts", "embed", "live"}
                else None
            )
    else:
        video_id = None

    if not video_id or not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise ValueError("Invalid YouTube URL or video ID")

    return video_id


def load_youtube_transcript(url_or_id: str) -> Document:

    video_id = extract_youtube_video_id(url_or_id)
    print(f"Processing YouTube video ID: {video_id}")

    transcript = YouTubeTranscriptApi().fetch(
        video_id,
        languages=["en"]
    )

    transcript_text = " ".join(
        snippet.text.strip()
        for snippet in transcript
        if snippet.text.strip()
    )

    if not transcript_text:
        raise ValueError("YouTube transcript is empty")

    return Document(
        page_content=transcript_text,
        metadata={
            "source": f"https://www.youtube.com/watch?v={video_id}",
            "video_id": video_id,
            "language": transcript.language_code,
            "is_generated": transcript.is_generated,
            "source_type": "youtube_transcript"
        }
    )