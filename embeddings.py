"""Embedding generation and vector store management."""
import os
import pickle
from typing import List, Optional, Dict, Any
import numpy as np

# Try to import OpenAI, fall back to local models
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False

import faiss

# Create a simple Document class if langchain doesn't have it
try:
    from langchain.docstore.document import Document
except ImportError:
    try:
        from langchain.schema import Document
    except ImportError:
        try:
            from langchain_core.documents import Document
        except ImportError:
            # Simple fallback Document class
            class Document:
                """Simple Document class for storing text and metadata."""
                def __init__(self, page_content: str = "", metadata: dict = None):
                    self.page_content = page_content
                    self.metadata = metadata or {}

import config


class EmbeddingManager:
    """Manages embedding generation and vector storage."""
    
    def __init__(self, use_local: Optional[bool] = None):
        self.use_local = use_local if use_local is not None else config.USE_LOCAL_MODELS
        self.vector_store_path = config.VECTOR_STORE_PATH
        self.index = None
        self.documents: List[Document] = []
        self.embedding_model = None
        
        if self.use_local and SENTENCE_TRANSFORMERS_AVAILABLE:
            self.embedding_model = SentenceTransformer(config.LOCAL_EMBEDDING_MODEL)
        elif OPENAI_AVAILABLE and config.OPENAI_API_KEY:
            self.client = OpenAI(api_key=config.OPENAI_API_KEY)
    
    def get_embeddings(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for a list of texts."""
        if self.use_local and self.embedding_model:
            embeddings = self.embedding_model.encode(texts, convert_to_numpy=True)
        elif OPENAI_AVAILABLE and config.OPENAI_API_KEY:
            response = self.client.embeddings.create(
                model=config.EMBEDDING_MODEL,
                input=texts
            )
            embeddings = np.array([e.embedding for e in response.data])
        else:
            # Fallback: simple hash-based embeddings
            embeddings = self._simple_embeddings(texts)
        
        # Normalize embeddings only if not empty
        if embeddings.shape[0] > 0:
            faiss.normalize_L2(embeddings)
        return embeddings
    
    def _simple_embeddings(self, texts: List[str]) -> np.ndarray:
        """Simple fallback embedding using TF-IDF-like approach."""
        from sklearn.feature_extraction.text import TfidfVectorizer
        vectorizer = TfidfVectorizer(max_features=384)
        embeddings = vectorizer.fit_transform(texts).toarray()
        return embeddings.astype(np.float32)
    
    def build_index(self, documents: List[Document]) -> None:
        """Build FAISS index from documents."""
        self.documents = documents
        texts = [doc.page_content for doc in documents]
        embeddings = self.get_embeddings(texts)
        
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)
        
        # Save index and documents
        self.save_index()
    
    def search(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """Search for similar documents."""
        if self.index is None:
            self.load_index()
        
        query_embedding = self.get_embeddings([query])
        scores, indices = self.index.search(query_embedding, min(k, len(self.documents)))
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.documents):
                results.append({
                    'content': self.documents[idx].page_content,
                    'metadata': self.documents[idx].metadata,
                    'score': float(score)
                })
        
        return results
    
    def save_index(self) -> None:
        """Save FAISS index and documents to disk."""
        os.makedirs(self.vector_store_path, exist_ok=True)
        
        if self.index:
            faiss.write_index(self.index, os.path.join(self.vector_store_path, 'index.faiss'))
        
        with open(os.path.join(self.vector_store_path, 'documents.pkl'), 'wb') as f:
            pickle.dump(self.documents, f)
    
    def load_index(self) -> None:
        """Load FAISS index and documents from disk."""
        index_path = os.path.join(self.vector_store_path, 'index.faiss')
        docs_path = os.path.join(self.vector_store_path, 'documents.pkl')
        
        if os.path.exists(index_path) and os.path.exists(docs_path):
            self.index = faiss.read_index(index_path)
            with open(docs_path, 'rb') as f:
                self.documents = pickle.load(f)


def create_embedding_manager() -> EmbeddingManager:
    """Factory function to create embedding manager."""
    return EmbeddingManager()