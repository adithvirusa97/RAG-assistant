import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List,Any
from langchain_text_splitters import RecursiveCharacterTextSplitter
from functools import lru_cache



class EmbeddingPipeline:
    def __init__(self,model_name,chunk_size:int=1000,chunk_overlap:int=100,model=None):
        self.model=model or get_embedding_model(model_name)
        self.chunk_size=chunk_size
        self.chunk_overlap=chunk_overlap
        print(f"Loaded embedding model: {model_name}")
    def chunk_documents(self,documents:List[Any])->List[Any]:
        spliter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                length_function=len,
                separators=["\n\n","\n"," ",""]
            )
        chunks = spliter.split_documents(documents)
        print(f"Split {len(documents)} documents into {len(chunks)} chunks")
        return chunks
      
 
    def embed_chunks(self,chunks:list[Any])-> np.ndarray:
        texts = [chunk.page_content for chunk in chunks]
        print(f"Generating embeddings for {len(texts)} texts...")
        embeddings = self.model.encode(texts,show_progress_bar=True)
        print(f"Embeddings shape: {embeddings.shape}")
        return embeddings



@lru_cache(maxsize=1)
def get_embedding_model(model_name):
    print(f"Loading embedding model: {model_name}")
    return SentenceTransformer(model_name)