import os
from dotenv import load_dotenv
from src.vector_store import FaissVectorStore
from langchain_groq import ChatGroq
from pathlib import Path
from src.data_loader import load_all_documents,load_youtube_transcript,extract_youtube_video_id
from src.config import (
    DATA_DIR,
    FAISS_DIR,
    EMBEDDING_MODEL,
    LLM_MODEL,
    GROQ_API_KEY,
    DEFAULT_TOP_K,
    MIN_SIMILARITY,
)



env_path = Path(__file__).resolve().parent.parent / "env/.env"



load_dotenv(dotenv_path=env_path)


class RAGSearch:
    def __init__(self):
        self.vectorstore = FaissVectorStore(
            persist_dir=str(FAISS_DIR),
            embedding_model=EMBEDDING_MODEL
        )

        if self.vectorstore.index is None:

            docs = load_all_documents(str(DATA_DIR))

            if docs:
                self.vectorstore.build_from_documents(docs)
            else:
                 print("No existing documents found. Starting with an empty vector store.")

            

        self.vectorstore.show_source_distribution()

        self._llm = None

    @property
    def llm(self):
        if self._llm is None:
            groq_api_key = GROQ_API_KEY

            if not groq_api_key:
                raise ValueError("GROQ_API_KEY is missing")

            self._llm = ChatGroq(
                groq_api_key=groq_api_key,
                model_name=LLM_MODEL,
                temperature=0.1,
                max_tokens=1024
            )

            print(f"Groq LLM initialized: {LLM_MODEL}")

        return self._llm

    def search_and_summarize(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K
    ) -> dict:

        results = self.vectorstore.query(query, top_k=top_k)

        filtered_results = [
            result
            for result in results
            if result["score"] >= MIN_SIMILARITY
        ]

        if not filtered_results:
            return {
                "answer": "I don't know based on the available documents.",
                "sources": []
            }

        texts = []
        sources = {}

        for result in filtered_results:
            metadata = result.get("metadata") or {}

            text = metadata.get("text")
            source = metadata.get("source")

            if not text:
                continue

            texts.append(text)

            if source:
                page = metadata.get("page")
                doc_id = metadata.get("doc_id")

                source_key = doc_id or source

                if source_key not in sources:
                    sources[source_key] = {
                        "source": source,
                        "pages": [],
                        "score": result["score"],
                        "doc_id": doc_id
                    }

                if page is not None and page not in sources[source_key]["pages"]:
                    sources[source_key]["pages"].append(page)

                sources[source_key]["score"] = max(
                    sources[source_key]["score"],
                    result["score"]
                )

        if not texts:
            return {
                "answer": "No relevant documents found.",
                "sources": []
            }

        context = "\n\n".join(texts)

        prompt = f"""
        You are a helpful assistant.

        Answer the question using only the provided context.

        If the answer is unavailable in the context,
        say you don't know.

        Context:
        {context}

        Question:
        {query}

        Answer:
        """

        response = self.llm.invoke([prompt])

        answer = response.content

        return {
            "answer": answer,
            "sources": list(sources.values())
        }

    def add_youtube_video(self, url: str):
        video_id = extract_youtube_video_id(url)

        print(f"Processing video: {video_id}")

        existing_video_ids = {
            item.get("video_id")
            for item in self.vectorstore.metadata
            if item.get("video_id")
        }

        if video_id in existing_video_ids:
            print(f"Video already exists: {video_id}")

            return {
                "success": False,
                "duplicate": True,
                "video_id": video_id,
                "message": "This YouTube video has already been added"
            }

        document = load_youtube_transcript(video_id)

        if not document.page_content.strip():
            raise ValueError("No transcript content found for this video")

        chunks_added = self.vectorstore.build_from_documents([document])

        self.vectorstore.debug_index()

        print(f"YouTube video added: {video_id}")

        return {
            "success": True,
            "duplicate": False,
            "video_id": video_id,
            "chunks_added": chunks_added,
            "message": "YouTube video indexed successfully"
        }