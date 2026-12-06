from src.data_loader import load_all_documents
from src.embedding import EmbeddingPipeline
from src.search import RAGSearch
from src.vector_store import FaissVectorStore

if __name__=="__main__":
    #load documents
    # docs = load_all_documents("data")
    # store = FaissVectorStore("faiss_store")
    # store.build_from_documents(docs)
    # store.load()
    
    
    
    # print(store.query("Annual General Meeting",top_k=3))



    #youtube search
    rag_search = RAGSearch()

    # rag_search.show_source_distribution()
    rag_search.add_youtube_video("https://youtu.be/Kz6IlDCyOUY?si=wKWtr8QhCM-12aD6") # pip package
    rag_search.add_youtube_video("https://youtu.be/2B-VAxCmhgA?si=PhBWbw3ASwXyo5yw") # channels
    response = rag_search.search_and_summarize(
        "What is channels?"
        # "Who won the FIFA World Cup?"
        # "How to add a CLI entry point"
    )
    print(response)



    #normal search
    # rag_search = RAGSearch()
    # query = "Case Study of SCoRe?"
    # summary = rag_search.search_and_summarize(query,top_k=3)
    # print("Summary :",summary)

