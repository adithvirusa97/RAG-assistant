import os
from dotenv import load_dotenv
from src.vector_store import FaissVectorStore
from langchain_groq import ChatGroq
from pathlib import Path
from src.data_loader import load_all_documents,load_youtube_transcript,extract_youtube_video_id




env_path = Path(__file__).resolve().parent.parent / "env/.env"



load_dotenv(dotenv_path=env_path)


class RAGSearch:
    def __init__(self, persist_dir: str = "faiss_store", embedding_model: str = "all-MiniLM-L6-v2", llm_model: str = "openai/gpt-oss-120b"):
        self.vectorstore = FaissVectorStore(persist_dir, embedding_model)

        faiss_path = os.path.join(persist_dir, "faiss.index")
        meta_path = os.path.join(persist_dir, "metadata.pkl")
        if not (os.path.exists(faiss_path) and os.path.exists(meta_path)):
           
            docs = load_all_documents("data")
            self.vectorstore.build_from_documents(docs)
        else:
            self.vectorstore.load()
        self.vectorstore.show_source_distribution()
        groq_api_key = os.getenv("GROQ_API_KEY")
        if not groq_api_key:
            raise ValueError("GROQ_API_KEY is missing")

        self.llm = ChatGroq(groq_api_key=groq_api_key, model_name=llm_model,temperature=0.1,max_tokens=1024)
        print(f"Groq LLM initialized: {llm_model}")

    def search_and_summarize(self, query: str, top_k: int = 5) -> str:
        results = self.vectorstore.query(query, top_k=top_k)
        # MIN_SIMILARITY = 0.40

        # filtered_results = [
        #     result
        #     for result in results
        #     if result["score"] >= MIN_SIMILARITY
        # ]
        # results=filtered_results
        if not results:
            return "I don't know based on the available documents."
        texts = []

        for result in results:
            metadata = result.get("metadata") or {}

            text = metadata.get("text")

            if text:
                texts.append(text)

        context = "\n\n".join(texts)
        if not context:
            return "No relevant documents found."
        prompt = f"""
            You are a helpful assistant.

            Answer the question using only the
            provided context.

            If the answer is not available in
            the context, say you don't know.

            Context:
            {context}

            Question:
            {query}

            Answer:
        """
        response = self.llm.invoke([prompt])
        return response.content
    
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