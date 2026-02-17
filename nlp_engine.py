"""
RAG-based NLP Engine for ASHA Health Chatbot
Uses sentence-transformers for embeddings and FAISS for vector retrieval
"""

import os
import re
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
import faiss


class RAGEngine:
    """
    RAG (Retrieval-Augmented Generation) Engine
    - Uses sentence-transformers for semantic embeddings
    - Uses FAISS for efficient vector similarity search
    - Returns top-k relevant contexts for LLM generation
    """

    _SCRIPT_RANGES = {
        "hi": (0x0900, 0x097F),  # Devanagari (Hindi)
        "ta": (0x0B80, 0x0BFF),  # Tamil
        "ml": (0x0D00, 0x0D7F),  # Malayalam
        "kn": (0x0C80, 0x0CFF),  # Kannada
    }

    def __init__(
        self,
        csv_path: str,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        similarity_threshold: float = 0.5,
        top_k: int = 3,
    ):
        self.csv_path = csv_path
        self.model_name = model_name
        self.similarity_threshold = similarity_threshold
        self.top_k = top_k
        self.languages_supported = ["en", "hi", "ta", "ml", "kn", "fr"]

        # Data structures
        self.df: Optional[pd.DataFrame] = None
        self.queries: List[str] = []
        self.responses: List[str] = []
        self.diseases: List[str] = []
        self.languages: List[str] = []
        
        # FAISS index and embeddings
        self.index: Optional[faiss.IndexFlatIP] = None
        self.embeddings: Optional[np.ndarray] = None
        
        # Sentence transformer model
        self.model: Optional[SentenceTransformer] = None

        self._load_model()
        self._load_and_index()

    def _load_model(self):
        """Load the sentence transformer model"""
        print(f"Loading embedding model: {self.model_name}")
        self.model = SentenceTransformer(self.model_name)
        print("Model loaded successfully")

    def _load_and_index(self):
        """Load CSV data and create FAISS index"""
        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(f"CSV dataset not found at: {self.csv_path}")

        print(f"Loading data from: {self.csv_path}")
        self.df = pd.read_csv(self.csv_path, dtype=str).fillna("")
        self.df.columns = [c.strip().lower() for c in self.df.columns]

        required = {"disease", "language", "user_query", "response"}
        if not required.issubset(set(self.df.columns)):
            raise ValueError(f"CSV must contain columns: {required}")

        self.df["language"] = self.df["language"].str.strip().str.lower()

        # Store all data
        self.queries = self.df["user_query"].tolist()
        self.responses = self.df["response"].tolist()
        self.diseases = self.df["disease"].tolist()
        self.languages = self.df["language"].tolist()

        # Create embeddings for all queries
        print(f"Creating embeddings for {len(self.queries)} queries...")
        self.embeddings = self.model.encode(
            self.queries, 
            convert_to_numpy=True,
            normalize_embeddings=True,  # For cosine similarity with inner product
            show_progress_bar=True
        )

        # Create FAISS index (using inner product for normalized vectors = cosine similarity)
        dimension = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(self.embeddings.astype(np.float32))
        
        print(f"FAISS index created with {self.index.ntotal} vectors")

    def detect_language(self, text: str) -> Tuple[str, float]:
        """Detect language from text based on script"""
        if not text.strip():
            return "en", 0.0

        # Check for non-Latin scripts
        for lang, (start, end) in self._SCRIPT_RANGES.items():
            if any(start <= ord(c) <= end for c in text):
                return lang, 0.99

        # Default to English for Latin script
        return "en", 0.80

    def retrieve(self, query: str, language: Optional[str] = None) -> List[Dict]:
        """
        Retrieve top-k relevant documents for a query
        
        Returns list of dicts with: query, response, disease, language, score
        """
        # Encode the query
        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        ).astype(np.float32)

        # Search in FAISS index
        scores, indices = self.index.search(query_embedding, self.top_k * 2)  # Get more, then filter
        
        results = []
        detected_lang, _ = self.detect_language(query) if not language else (language, 0.99)
        
        for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx == -1:  # FAISS returns -1 for empty results
                continue
            if score < self.similarity_threshold:
                continue
                
            result = {
                "query": self.queries[idx],
                "response": self.responses[idx],
                "disease": self.diseases[idx],
                "language": self.languages[idx],
                "score": float(score)
            }
            
            # Prioritize same language results
            if language and self.languages[idx] == language:
                result["score"] += 0.1  # Boost same-language results
                
            results.append(result)

        # Sort by score and return top_k
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:self.top_k]

    def get_context_for_generation(self, query: str, language: Optional[str] = None) -> Tuple[str, List[Dict]]:
        """
        Get formatted context string for LLM generation
        
        Returns: (context_string, retrieved_documents)
        """
        retrieved = self.retrieve(query, language)
        
        if not retrieved:
            return "", []

        # Format context for generation
        context_parts = []
        for i, doc in enumerate(retrieved, 1):
            context_parts.append(
                f"[{i}] Disease: {doc['disease']}\n"
                f"    Related Query: {doc['query']}\n"
                f"    Answer: {doc['response']}\n"
                f"    (Language: {doc['language']}, Relevance: {doc['score']:.2f})"
            )
        
        context_string = "\n\n".join(context_parts)
        return context_string, retrieved

    def get_response(self, text: str, language: Optional[str] = None) -> Dict:
        """
        Get response using RAG retrieval (without LLM generation)
        For backward compatibility with simple retrieval-only mode
        """
        detected_lang, conf = self.detect_language(text) if not language or language == "auto" else (language, 0.99)
        
        retrieved = self.retrieve(text, detected_lang)
        
        if retrieved and retrieved[0]["score"] >= self.similarity_threshold:
            best = retrieved[0]
            return {
                "response": best["response"],
                "language": best["language"],
                "score": f"{best['score']:.4f}",
                "disease": best["disease"],
                "source": "rag_retrieval"
            }

        # Fallback
        return {
            "response": "I could not find a verified answer. Please consult a healthcare professional.",
            "language": detected_lang,
            "score": "0.0000",
            "disease": None,
            "source": "fallback"
        }
