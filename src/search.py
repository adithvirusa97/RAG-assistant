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

            if not docs:
                raise ValueError("No documents available for ingestion")

            self.vectorstore.build_from_documents(docs)

        self.vectorstore.show_source_distribution()

        groq_api_key = os.getenv("GROQ_API_KEY")

        if not groq_api_key:
            raise ValueError("GROQ_API_KEY is missing")

        self.llm = ChatGroq(
            groq_api_key=GROQ_API_KEY,
            model_name=LLM_MODEL,
            temperature=0.1,
            max_tokens=1024
        )

        print(f"Groq LLM initialized: {LLM_MODEL}")

    def search_and_summarize(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K
    ) -> str:

        results = self.vectorstore.query(query, top_k=top_k)

        filtered_results = [
            result
            for result in results
            if result["score"] >= MIN_SIMILARITY
        ]

        if not filtered_results:
            return "I don't know based on the available documents."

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

                source_key = (source, page)

                if source_key not in sources:
                    sources[source_key] = {
                        "source": source,
                        "page": page,
                        "score": result["score"]
                    }

        if not texts:
            return "No relevant documents found."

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

        citation_text = []

        for index, item in enumerate(sources.values(), start=1):

            source = item["source"]
            page = item["page"]
            score = item["score"]

            if source.startswith("http"):
                source_name = source
            else:
                source_name = os.path.basename(source)

            citation = f"{index}. {source_name}"

            if page is not None and not source.startswith("http"):
                citation += f" | Page: {page + 1}"

            citation += f" | Relevance: {score:.2f}"

            citation_text.append(citation)

        if citation_text:
            answer += "\n\nSources:\n" + "\n".join(citation_text)

        return answer
    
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
            return

        document = load_youtube_transcript(video_id)

        print("VIDEO METADATA:", document.metadata)
        print("TRANSCRIPT PREVIEW:")
        print(document.page_content[:500])

        self.vectorstore.build_from_documents([document])

        self.vectorstore.debug_index()

        print(f"YouTube video added: {video_id}")