import os
from sentence_transformers import SentenceTransformer
from typing import List,Any
from src.embedding import EmbeddingPipeline
import numpy as np
import faiss,pickle
from collections import Counter,defaultdict
import hashlib
import tempfile


class FaissVectorStore:
    def __init__(self,persist_dir:str="faiss_store",embedding_model:str="all-MiniLM-L6-v2",chunk_size:int=1000,chunk_overlap:int=100):
        self.persist_dir = persist_dir
        self.faiss_path = os.path.join(persist_dir, "faiss.index")
        self.meta_path = os.path.join(persist_dir, "metadata.pkl")
        os.makedirs(self.persist_dir,exist_ok=True)
        self.index=None
        self.metadata=[]
        # self.embedding_model=embedding_model
        # self.model = SentenceTransformer(embedding_model)
        # self.chunk_size = chunk_size
        self.embedding_model = embedding_model
        self._model = None
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        if self.exists():
            self.load()
        print(f"Configured embedding model: {embedding_model}")
    @property
    def model(self):
        if self._model is None:
            print(f"Loading embedding model: {self.embedding_model}")
            self._model = SentenceTransformer(self.embedding_model)

        return self._model
    def exists(self) -> bool:
        return os.path.exists(self.faiss_path) and os.path.exists(self.meta_path)
    
    def debug_index(self):

        print("\n========== VECTOR STORE DEBUG ==========")

        print("FAISS vectors:", self.index.ntotal if self.index else 0)
        print("Metadata entries:", len(self.metadata))

        for i, metadata in enumerate(self.metadata):
            if not metadata or not metadata.get("text"):
                print(f"Invalid metadata at index: {i}")

        print("========================================\n")
    def build_from_documents(self, documents: List[Any])-> int:

        grouped_documents = {}

        
        for document in documents:
            content_hash = document.metadata.get("content_hash")
            source = document.metadata.get("source", "unknown")
            group_key = content_hash or source
            grouped_documents.setdefault(group_key, []).append(document)

        new_documents = []


        for identifier, pages in grouped_documents.items():

            content_hash = pages[0].metadata.get("content_hash")
            source = pages[0].metadata.get("source", "unknown")

            if content_hash:
                exists = any(
                    metadata.get("content_hash") == content_hash
                    for metadata in self.metadata
                )
            else:
                exists = self.document_exists(source)

            if exists:
                print(f"Document already exists: {source}")
                continue

            doc_id = self.generate_document_id(identifier)

            for page in pages:
                page.metadata["doc_id"] = doc_id
                new_documents.append(page)

        print(f"Building vector store from {len(new_documents)} new pages")

        if not new_documents:
            print("No new documents to add.")
            return 0

        emb_pipe = EmbeddingPipeline(
            model_name=self.embedding_model,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            model=self.model
        )

        chunks = emb_pipe.chunk_documents(new_documents)

        if not chunks:
            raise ValueError("No valid document chunks generated")

        embeddings = emb_pipe.embed_chunks(chunks)

        chunk_counts = defaultdict(int)
        metadatas = []

        for chunk in chunks:

            doc_id = chunk.metadata["doc_id"]

            chunk_index = chunk_counts[doc_id]
            chunk_counts[doc_id] += 1

            chunk_id = f"{doc_id}_{chunk_index}"

            metadata = {
                **chunk.metadata,
                "text": chunk.page_content,
                "doc_id": doc_id,
                "chunk_id": chunk_id,
                "chunk_index": chunk_index,
            }

            metadatas.append(metadata)

        print("\n========== METADATA VALIDATION ==========")

        for metadata in metadatas[:5]:
            print({
                "doc_id": metadata["doc_id"],
                "chunk_id": metadata["chunk_id"],
                "chunk_index": metadata["chunk_index"],
                "source": metadata.get("source"),
                "page": metadata.get("page")
            })

        print(f"Total chunks generated: {len(metadatas)}")
        print("=========================================")

        self.add_embeddings(
            np.array(embeddings).astype("float32"),
            metadatas
        )

        print(f"Vector store built and saved to {self.persist_dir}")
        return len(metadatas)
    def add_embeddings(self, embeddings, metadatas=None):
        embeddings = np.asarray(embeddings, dtype=np.float32)

        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a 2D array")

        if embeddings.shape[0] == 0:
            raise ValueError("No embeddings provided")

        if not np.isfinite(embeddings).all():
            raise ValueError("Embeddings contain NaN or infinity")

        expected_dim = self.model.get_embedding_dimension()

        if embeddings.shape[1] != expected_dim:
            raise ValueError(
                f"Expected dimension {expected_dim}, "
                f"received {embeddings.shape[1]}"
            )

        if metadatas is None:
            raise ValueError("Metadata is required")

        if len(embeddings) != len(metadatas):
            raise ValueError("Embedding and metadata counts do not match")

        if not all(isinstance(item, dict) for item in metadatas):
            raise ValueError("Every metadata entry must be a dictionary")

        if self.index is not None:
            if self.index.d != expected_dim:
                raise ValueError("FAISS index dimension mismatch")

            if self.index.ntotal != len(self.metadata):
                raise ValueError("FAISS index and metadata are inconsistent")

            candidate_index = faiss.IndexFlatIP(expected_dim)

            if self.index.ntotal:
                existing = self.index.reconstruct_n(
                    0, self.index.ntotal
                )
                candidate_index.add(
                    np.ascontiguousarray(existing, dtype=np.float32)
                )
        else:
            candidate_index = faiss.IndexFlatIP(expected_dim)

        new_embeddings = np.ascontiguousarray(embeddings.copy())

        # Reject zero-length vectors before normalization.
        norms = np.linalg.norm(new_embeddings, axis=1)
        if np.any(norms == 0):
            raise ValueError("Zero-length embeddings are not allowed")

        faiss.normalize_L2(new_embeddings)
        candidate_index.add(new_embeddings)

        candidate_metadata = self.metadata + list(metadatas)

        if candidate_index.ntotal != len(candidate_metadata):
            raise ValueError("Candidate index and metadata mismatch")

        # Preserve the previous in-memory state.
        old_index = self.index
        old_metadata = self.metadata

        # Commit candidate and persist it.
        self.index = candidate_index
        self.metadata = candidate_metadata

        try:
            self.save()
        except Exception:
            self.index = old_index
            self.metadata = old_metadata
            raise

        print(
            f"Added {len(new_embeddings)} embeddings. "
            f"Total vectors: {self.index.ntotal}"
        )
    def save(self):
        if self.index is None:
            raise ValueError("FAISS index is not initialized")

        if self.index.ntotal != len(self.metadata):
            raise ValueError("FAISS index and metadata mismatch")

        temp_faiss = None
        temp_metadata = None

        try:
            faiss_fd, temp_faiss = tempfile.mkstemp(
                prefix=".faiss_",
                suffix=".tmp",
                dir=self.persist_dir
            )
            os.close(faiss_fd)

            metadata_fd, temp_metadata = tempfile.mkstemp(
                prefix=".metadata_",
                suffix=".tmp",
                dir=self.persist_dir
            )
            os.close(metadata_fd)

            faiss.write_index(self.index, temp_faiss)


            with open(temp_metadata, "wb") as f:
                pickle.dump(self.metadata, f)
                f.flush()
                os.fsync(f.fileno())

            os.replace(temp_faiss, self.faiss_path)
            os.replace(temp_metadata, self.meta_path)

            print("Vector store saved successfully")

        finally:
            for path in (temp_faiss, temp_metadata):
                if path and os.path.exists(path):
                    os.remove(path)
    def load(self):

        if not os.path.exists(self.faiss_path):
            raise FileNotFoundError(self.faiss_path)

        if not os.path.exists(self.meta_path):
            raise FileNotFoundError(self.meta_path)

        index = faiss.read_index(self.faiss_path)

        with open(self.meta_path, "rb") as f:
            metadata = pickle.load(f)

        if not isinstance(metadata, list):
            raise ValueError("Invalid metadata format")

        if index.ntotal != len(metadata):
            raise ValueError("FAISS index and metadata mismatch")

        # expected_dim = self.model.get_embedding_dimension()

        # if index.d != expected_dim:
        #     raise ValueError("Embedding dimension mismatch")

        self.index = index
        self.metadata = metadata

        print(f"Loaded {index.ntotal} vectors")

    def search(self, query_embeddings: np.ndarray, top_k: int = 5):

        if not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        if self.index is None or self.index.ntotal == 0:
            return []

        query_embeddings = np.asarray(
            query_embeddings,
            dtype=np.float32
        )

        if query_embeddings.ndim != 2:
            raise ValueError("Query embeddings must be a 2D array")

        if query_embeddings.shape[1] != self.index.d:
            raise ValueError("Query embedding dimension mismatch")

        if not np.isfinite(query_embeddings).all():
            raise ValueError("Query embeddings contain invalid values")

        faiss.normalize_L2(query_embeddings)

        scores, indices = self.index.search(
            query_embeddings,
            min(top_k, self.index.ntotal)
        )

        results = []

        for idx, score in zip(indices[0], scores[0]):

            if idx < 0:
                continue

            results.append({
                "index": int(idx),
                "score": float(score),
                "metadata": self.metadata[idx]
            })

        return results
    def query(self,query_text:str,top_k:int=5):
        print(f"Querying vector store for : '{query_text}'")
        query_emb = self.model.encode([query_text]).astype('float32')
        faiss.normalize_L2(query_emb)
        return self.search(query_emb,top_k)

    def reset(self):
        self.index = None
        self.metadata = []
        faiss_path = os.path.join(self.persist_dir, "faiss.index")
        meta_path = os.path.join(self.persist_dir, "metadata.pkl")
        if os.path.exists(faiss_path):
            os.remove(faiss_path)

        if os.path.exists(meta_path):
            os.remove(meta_path)
        print("Vector store cleared")
    def show_source_distribution(self):
        sources = [
            item.get("source", "Unknown")
            for item in self.metadata
        ]

        distribution = Counter(sources)

        print("\n========== SOURCE DISTRIBUTION ==========")

        for source, count in distribution.items():
            print(f"{source}: {count} chunks")

        print(f"\nTotal chunks: {len(self.metadata)}")
        print("========================================")
    def generate_document_id(self, source):
        return hashlib.sha256(
            source.encode("utf-8")
        ).hexdigest()[:16]
    def document_exists(self, source):
        doc_id = self.generate_document_id(source)

        return any(
            metadata.get("doc_id") == doc_id
            for metadata in self.metadata
        )
    def list_documents(self):
        documents = {}

        for metadata in self.metadata:
            doc_id = metadata.get("doc_id")

            if not doc_id:
                continue

            if doc_id not in documents:
                documents[doc_id] = {
                   "doc_id": doc_id,
                    "source": metadata.get("source"),
                    "source_type": metadata.get("source_type", "file"),
                    "uploaded_at": metadata.get("uploaded_at"),
                    "file_size": metadata.get("file_size"),
                    "chunks": 0
                }

            documents[doc_id]["chunks"] += 1

        return list(documents.values())
    def delete_document(self, doc_id: str) -> bool:

        if self.index is None:
            raise ValueError("FAISS index is not initialized")

        if self.index.ntotal != len(self.metadata):
            raise ValueError("FAISS index and metadata are inconsistent")

        remaining_indices = [
            i
            for i, metadata in enumerate(self.metadata)
            if metadata.get("doc_id") != doc_id
        ]

        deleted_count = len(self.metadata) - len(remaining_indices)

        if deleted_count == 0:
            print(f"[WARNING] Document not found: {doc_id}")
            return False

        all_embeddings = self.index.reconstruct_n(
            0,
            self.index.ntotal
        )

        if remaining_indices:
            remaining_embeddings = all_embeddings[
                remaining_indices
            ]
        else:
            remaining_embeddings = np.empty(
                (0, self.index.d),
                dtype=np.float32
            )

        remaining_metadata = [
            self.metadata[i]
            for i in remaining_indices
        ]

        new_index = faiss.IndexFlatIP(self.index.d)

        if len(remaining_embeddings) > 0:
            new_index.add(
                np.ascontiguousarray(
                    remaining_embeddings,
                    dtype=np.float32
                )
            )

        if new_index.ntotal != len(remaining_metadata):
            raise ValueError("Rebuilt index and metadata mismatch")

        old_index = self.index
        old_metadata = self.metadata

        self.index = new_index
        self.metadata = remaining_metadata

        try:
            self.save()

        except Exception:
            self.index = old_index
            self.metadata = old_metadata
            raise

        print(
            f"Deleted document: {doc_id} "
            f"({deleted_count} chunks removed)"
        )

        print(f"Remaining vectors: {self.index.ntotal}")

        return True
    