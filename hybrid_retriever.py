"""
Hybrid Retrieval Engine

This module implements a comprehensive hybrid retrieval system that combines:
1. Dense semantic search across multiple vector databases
2. Sparse keyword-based retrieval (BM25)
3. Metadata filtering based on extracted query information

The system supports multi-vector retrieval across three embedding models and
intelligently combines results for optimal relevance.

Author: AI Assistant
Date: 2025
"""

import os
import json
import logging
import math
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from collections import defaultdict

import numpy as np
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure
import openai
import voyageai
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """Data class for retrieval results."""
    chunk_id: str
    text: str
    score: float
    model: str
    level: str
    parent_id: Optional[str]
    metadata: Dict[str, Any]
    retrieval_method: str  # 'dense', 'sparse', 'hybrid'


@dataclass
class SearchResults:
    """Data class for complete search results."""
    query_info: Dict[str, Any]
    results: List[RetrievalResult]
    retrieval_timestamp: str
    total_results: int
    models_used: List[str]
    retrieval_methods: List[str]


class DenseRetriever:
    """
    Dense semantic retriever for vector-based similarity search.
    Supports multiple embedding models and MongoDB Atlas vector search.
    """
    
    def __init__(self, model_name: str, mongodb_collection, embedding_generator=None):
        """
        Initialize dense retriever for a specific embedding model.
        
        Args:
            model_name: Name of the embedding model
            mongodb_collection: MongoDB collection with vector data
            embedding_generator: Optional embedding generator for query encoding
        """
        self.model_name = model_name
        self.collection = mongodb_collection
        self.embedding_generator = embedding_generator
        
        # Model-specific configurations
        self.model_configs = {
            "industry-bert-insurance-v0.1": {"dimensions": 384, "similarity": "cosine"},
            "text-embedding-3-large": {"dimensions": 3072, "similarity": "cosine"},
            "voyage-lite-02-instruct": {"dimensions": 1024, "similarity": "cosine"}
        }
        
        self.config = self.model_configs.get(model_name, {"dimensions": 384, "similarity": "cosine"})
        logger.info(f"Initialized DenseRetriever for model: {model_name}")
    
    def encode_query(self, query: str) -> Optional[List[float]]:
        """
        Encode query text into embedding vector.
        
        Args:
            query: Query text to encode
            
        Returns:
            Embedding vector or None if encoding fails
        """
        if not self.embedding_generator:
            logger.warning(f"No embedding generator available for {self.model_name}")
            return None
        
        try:
            embedding = self.embedding_generator.generate_embedding(query, self.model_name)
            return embedding
        except Exception as e:
            logger.error(f"Error encoding query with {self.model_name}: {e}")
            return None
    
    def search(self, query: str, k: int = 10, min_score: float = 0.5) -> List[RetrievalResult]:
        """
        Perform dense semantic search.
        
        Args:
            query: Search query
            k: Number of results to return
            min_score: Minimum similarity score threshold
            
        Returns:
            List of retrieval results
        """
        try:
            # Encode query
            query_embedding = self.encode_query(query)
            if not query_embedding:
                logger.warning(f"Could not encode query for {self.model_name}")
                return []
            
            # Perform vector search in MongoDB
            # Note: This is a simplified implementation
            # In practice, you'd use MongoDB Atlas Vector Search
            results = self._mongodb_vector_search(query_embedding, k, min_score)
            
            return results
            
        except Exception as e:
            logger.error(f"Error in dense search with {self.model_name}: {e}")
            return []
    
    def _mongodb_vector_search(self, query_embedding: List[float], k: int, min_score: float) -> List[RetrievalResult]:
        """
        Perform vector search in MongoDB collection.
        This is a simplified implementation - in practice you'd use Atlas Vector Search.
        """
        try:
            # Find documents with the same model
            cursor = self.collection.find({"model": self.model_name}).limit(k * 2)
            documents = list(cursor)
            
            if not documents:
                logger.warning(f"No documents found for model {self.model_name}")
                return []
            
            # Calculate cosine similarity manually (simplified approach)
            results = []
            query_vector = np.array(query_embedding)
            
            for doc in documents:
                try:
                    doc_vector = np.array(doc.get('embedding', []))
                    if len(doc_vector) == 0:
                        continue
                    
                    # Calculate cosine similarity
                    similarity = np.dot(query_vector, doc_vector) / (
                        np.linalg.norm(query_vector) * np.linalg.norm(doc_vector)
                    )
                    
                    if similarity >= min_score:
                        result = RetrievalResult(
                            chunk_id=doc.get('chunk_id', ''),
                            text=doc.get('text', ''),
                            score=float(similarity),
                            model=doc.get('model', ''),
                            level=doc.get('level', ''),
                            parent_id=doc.get('parent_id'),
                            metadata=doc.get('metadata', {}),
                            retrieval_method='dense'
                        )
                        results.append(result)
                
                except Exception as e:
                    logger.warning(f"Error processing document {doc.get('chunk_id', 'unknown')}: {e}")
                    continue
            
            # Sort by similarity score
            results.sort(key=lambda x: x.score, reverse=True)
            return results[:k]
            
        except Exception as e:
            logger.error(f"Error in MongoDB vector search: {e}")
            return []


class SparseRetriever:
    """
    Sparse keyword-based retriever using TF-IDF and BM25-like scoring.
    """
    
    def __init__(self, mongodb_collection):
        """
        Initialize sparse retriever.
        
        Args:
            mongodb_collection: MongoDB collection with text data
        """
        self.collection = mongodb_collection
        self.vectorizer = None
        self.tfidf_matrix = None
        self.documents = []
        self.doc_mapping = {}
        
        self._build_index()
        logger.info("Initialized SparseRetriever")
    
    def _build_index(self):
        """Build TF-IDF index from MongoDB documents."""
        try:
            # Load all documents
            cursor = self.collection.find({}, {"text": 1, "chunk_id": 1, "level": 1, "model": 1, "metadata": 1})
            all_docs = list(cursor)
            
            if not all_docs:
                logger.warning("No documents found for sparse indexing")
                return
            
            # Extract text and build mapping
            texts = []
            for i, doc in enumerate(all_docs):
                text = doc.get('text', '')
                texts.append(text)
                self.doc_mapping[i] = doc
            
            # Build TF-IDF index
            self.vectorizer = TfidfVectorizer(
                max_features=10000,
                stop_words='english',
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.95
            )
            
            self.tfidf_matrix = self.vectorizer.fit_transform(texts)
            self.documents = texts
            
            logger.info(f"Built sparse index with {len(texts)} documents")
            
        except Exception as e:
            logger.error(f"Error building sparse index: {e}")
    
    def search(self, query: str, k: int = 10, min_score: float = 0.1) -> List[RetrievalResult]:
        """
        Perform sparse keyword search.
        
        Args:
            query: Search query
            k: Number of results to return
            min_score: Minimum TF-IDF score threshold
            
        Returns:
            List of retrieval results
        """
        if not self.vectorizer or self.tfidf_matrix is None:
            logger.warning("Sparse index not available")
            return []
        
        try:
            # Vectorize query
            query_vector = self.vectorizer.transform([query])
            
            # Calculate similarities
            similarities = cosine_similarity(query_vector, self.tfidf_matrix).flatten()
            
            # Get top-k results
            top_indices = similarities.argsort()[-k:][::-1]
            
            results = []
            for idx in top_indices:
                score = similarities[idx]
                if score >= min_score:
                    doc_info = self.doc_mapping[idx]
                    
                    result = RetrievalResult(
                        chunk_id=doc_info.get('chunk_id', ''),
                        text=doc_info.get('text', ''),
                        score=float(score),
                        model=doc_info.get('model', ''),
                        level=doc_info.get('level', ''),
                        parent_id=doc_info.get('parent_id'),
                        metadata=doc_info.get('metadata', {}),
                        retrieval_method='sparse'
                    )
                    results.append(result)
            
            logger.info(f"Sparse search returned {len(results)} results")
            return results
            
        except Exception as e:
            logger.error(f"Error in sparse search: {e}")
            return []


class MetadataFilter:
    """
    Metadata-based filtering for retrieval results.
    Filters based on geographic, demographic, and policy constraints.
    """
    
    def __init__(self):
        """Initialize metadata filter."""
        self.region_mappings = {
            'mumbai': 'MH-01', 'pune': 'MH-02', 'delhi': 'DL-01', 'bangalore': 'KA-01',
            'chennai': 'TN-01', 'hyderabad': 'TG-01', 'kolkata': 'WB-01', 'ahmedabad': 'GJ-01'
        }
        logger.info("Initialized MetadataFilter")
    
    def filter(self, results: List[RetrievalResult], query_info: Dict[str, Any]) -> List[RetrievalResult]:
        """
        Filter results based on extracted query metadata.
        
        Args:
            results: List of retrieval results to filter
            query_info: Extracted query information
            
        Returns:
            Filtered list of results
        """
        if not results:
            return results
        
        filtered_results = []
        
        for result in results:
            if self._passes_filters(result, query_info):
                # Boost score based on metadata relevance
                boosted_score = self._calculate_metadata_boost(result, query_info)
                result.score = min(1.0, result.score * boosted_score)
                filtered_results.append(result)
        
        logger.info(f"Filtered {len(results)} -> {len(filtered_results)} results")
        return filtered_results
    
    def _passes_filters(self, result: RetrievalResult, query_info: Dict[str, Any]) -> bool:
        """Check if result passes metadata filters."""
        # Geographic filter
        query_location = query_info.get('geographic', {}).get('location')
        if query_location:
            # This is a simplified check - in practice you'd have more sophisticated location matching
            if query_location.lower() not in result.text.lower():
                # Allow some flexibility in location matching
                pass
        
        # Level-based filtering (prefer more specific levels for detailed queries)
        medical_info = query_info.get('medical', {})
        if medical_info.get('procedure'):
            # Prefer clause and sentence level for specific medical procedures
            if result.level in ['clause', 'sentence']:
                return True
        
        return True  # Default to including result
    
    def _calculate_metadata_boost(self, result: RetrievalResult, query_info: Dict[str, Any]) -> float:
        """Calculate metadata relevance boost factor."""
        boost = 1.0
        
        # Geographic boost
        query_location = query_info.get('geographic', {}).get('location')
        if query_location and query_location.lower() in result.text.lower():
            boost *= 1.2
        
        # Medical procedure boost
        procedure = query_info.get('medical', {}).get('procedure')
        if procedure and procedure.lower() in result.text.lower():
            boost *= 1.3
        
        # Level-specific boost
        if result.level == 'sentence' and procedure:
            boost *= 1.1  # Sentence-level is good for specific procedures
        elif result.level == 'policy' and not procedure:
            boost *= 1.1  # Policy-level is good for general queries
        
        return boost


class HybridRetriever:
    """
    Main hybrid retrieval engine combining dense, sparse, and metadata filtering.
    Supports multi-vector retrieval across multiple embedding models.
    """
    
    def __init__(self, storage_dir: str = "retrieval_results"):
        """
        Initialize hybrid retriever.
        
        Args:
            storage_dir: Directory to store retrieval results
        """
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(exist_ok=True)
        
        # Initialize MongoDB connection
        self.mongodb_client = self._init_mongodb()
        self.collection = self.mongodb_client[os.getenv('DATABASE_NAME', 'insurance_rag')][
            os.getenv('COLLECTION_NAME', 'policy_chunks')
        ]
        
        # Initialize embedding generator (from existing pipeline)
        from vectorbd import EmbeddingGenerator
        self.embedding_generator = EmbeddingGenerator()
        
        # Initialize retrievers
        self.dense_retrievers = self._init_dense_retrievers()
        self.sparse_retriever = SparseRetriever(self.collection)
        self.metadata_filter = MetadataFilter()
        
        logger.info("Hybrid Retriever initialized")
    
    def _init_mongodb(self) -> MongoClient:
        """Initialize MongoDB connection."""
        uri = os.getenv('MONGODB_URI')
        if not uri:
            raise ValueError("MONGODB_URI not found in environment variables")
        
        try:
            client = MongoClient(uri)
            client.admin.command('ping')
            logger.info("Connected to MongoDB for retrieval")
            return client
        except ConnectionFailure as e:
            logger.error(f"Failed to connect to MongoDB: {e}")
            raise
    
    def _init_dense_retrievers(self) -> Dict[str, DenseRetriever]:
        """Initialize dense retrievers for all embedding models."""
        models = ["industry-bert-insurance-v0.1", "text-embedding-3-large", "voyage-lite-02-instruct"]
        retrievers = {}
        
        for model_name in models:
            try:
                retriever = DenseRetriever(model_name, self.collection, self.embedding_generator)
                retrievers[model_name] = retriever
                logger.info(f"Initialized dense retriever for {model_name}")
            except Exception as e:
                logger.error(f"Failed to initialize retriever for {model_name}: {e}")
        
        return retrievers
    
    def retrieve(self, processed_query: Dict[str, Any], k: int = 20) -> List[RetrievalResult]:
        """
        Main retrieval method combining dense, sparse, and metadata filtering.
        
        Args:
            processed_query: Output from InsuranceQueryProcessor.parse_query()
            k: Total number of results to return
            
        Returns:
            Ranked list of retrieval results
        """
        try:
            logger.info("Starting hybrid retrieval")
            
            # Extract queries
            semantic_query = processed_query.get('semantic_query', '')
            keyword_query = processed_query.get('keyword_query', '')
            
            if not semantic_query and not keyword_query:
                logger.warning("No queries available for retrieval")
                return []
            
            # Perform multi-vector dense retrieval
            dense_results = self._multi_vector_dense_retrieval(semantic_query, k // 2)
            
            # Perform sparse retrieval
            sparse_results = self.sparse_retriever.search(keyword_query, k // 2)
            
            # Combine results
            combined_results = self._combine_results(dense_results, sparse_results)
            
            # Apply metadata filtering
            filtered_results = self.metadata_filter.filter(combined_results, processed_query)
            
            # Re-rank results
            final_results = self._rerank_results(filtered_results, processed_query)
            
            # Store results
            search_results = SearchResults(
                query_info=processed_query,
                results=final_results[:k],
                retrieval_timestamp=datetime.now().isoformat(),
                total_results=len(final_results),
                models_used=list(self.dense_retrievers.keys()),
                retrieval_methods=['dense', 'sparse', 'hybrid']
            )
            
            self._store_search_results(search_results)
            
            logger.info(f"Hybrid retrieval completed: {len(final_results[:k])} results")
            return final_results[:k]
            
        except Exception as e:
            logger.error(f"Error in hybrid retrieval: {e}")
            return []
    
    def _multi_vector_dense_retrieval(self, query: str, k: int) -> List[RetrievalResult]:
        """
        Perform dense retrieval across all embedding models.
        
        Args:
            query: Semantic query string
            k: Number of results per model
            
        Returns:
            Combined dense retrieval results
        """
        all_dense_results = []
        results_per_model = max(1, k // len(self.dense_retrievers))
        
        for model_name, retriever in self.dense_retrievers.items():
            try:
                model_results = retriever.search(query, results_per_model)
                all_dense_results.extend(model_results)
                logger.info(f"Dense retrieval from {model_name}: {len(model_results)} results")
            except Exception as e:
                logger.error(f"Error in dense retrieval with {model_name}: {e}")
                continue
        
        return all_dense_results
    
    def _combine_results(self, dense_results: List[RetrievalResult], 
                        sparse_results: List[RetrievalResult]) -> List[RetrievalResult]:
        """
        Combine dense and sparse retrieval results.
        
        Args:
            dense_results: Results from dense retrieval
            sparse_results: Results from sparse retrieval
            
        Returns:
            Combined and deduplicated results
        """
        # Use chunk_id for deduplication
        seen_chunks = set()
        combined_results = []
        
        # Add dense results first (typically higher quality)
        for result in dense_results:
            if result.chunk_id not in seen_chunks:
                seen_chunks.add(result.chunk_id)
                combined_results.append(result)
        
        # Add sparse results
        for result in sparse_results:
            if result.chunk_id not in seen_chunks:
                seen_chunks.add(result.chunk_id)
                # Mark as hybrid if it complements dense results
                result.retrieval_method = 'hybrid'
                combined_results.append(result)
        
        logger.info(f"Combined {len(dense_results)} dense + {len(sparse_results)} sparse = {len(combined_results)} unique results")
        return combined_results
    
    def _rerank_results(self, results: List[RetrievalResult], query_info: Dict[str, Any]) -> List[RetrievalResult]:
        """
        Re-rank combined results based on multiple factors.
        
        Args:
            results: Combined retrieval results
            query_info: Processed query information
            
        Returns:
            Re-ranked results
        """
        if not results:
            return results
        
        # Normalize scores by retrieval method
        dense_results = [r for r in results if r.retrieval_method == 'dense']
        sparse_results = [r for r in results if r.retrieval_method in ['sparse', 'hybrid']]
        
        # Normalize scores within each group
        if dense_results:
            max_dense_score = max(r.score for r in dense_results)
            for result in dense_results:
                result.score = result.score / max_dense_score if max_dense_score > 0 else 0
        
        if sparse_results:
            max_sparse_score = max(r.score for r in sparse_results)
            for result in sparse_results:
                result.score = result.score / max_sparse_score if max_sparse_score > 0 else 0
        
        # Apply weights (dense typically more important for semantic similarity)
        dense_weight = 0.7
        sparse_weight = 0.3
        
        for result in results:
            if result.retrieval_method == 'dense':
                result.score *= dense_weight
            else:
                result.score *= sparse_weight
        
        # Sort by final score
        results.sort(key=lambda x: x.score, reverse=True)
        
        return results
    
    def _store_search_results(self, search_results: SearchResults) -> None:
        """Store search results to JSON file."""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"search_results_{timestamp}.json"
            filepath = self.storage_dir / filename
            
            # Convert to dictionary for JSON serialization
            data = asdict(search_results)
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Search results stored to: {filepath}")
            
        except Exception as e:
            logger.error(f"Error storing search results: {e}")
    
    def close(self):
        """Close MongoDB connection."""
        if self.mongodb_client:
            self.mongodb_client.close()
            logger.info("MongoDB connection closed")


def main():
    """
    Example usage of the Hybrid Retrieval Engine.
    """
    print("Hybrid Retrieval Engine - Example Usage")
    print("=" * 60)
    
    try:
        # Initialize components
        from insurance_query_processor import InsuranceQueryProcessor
        
        query_processor = InsuranceQueryProcessor()
        hybrid_retriever = HybridRetriever()
        
        # Test query
        test_query = "46M, knee surgery, Pune, 3-month policy"
        
        print(f"Processing query: {test_query}")
        print("-" * 40)
        
        # Process query
        processed_query = query_processor.parse_query(test_query)
        print("Processed Query:")
        print(json.dumps(processed_query, indent=2))
        
        # Perform retrieval
        results = hybrid_retriever.retrieve(processed_query, k=10)
        
        print(f"\nRetrieval Results: {len(results)} found")
        print("-" * 40)
        
        for i, result in enumerate(results[:5], 1):  # Show top 5
            print(f"\nResult {i}:")
            print(f"  Chunk ID: {result.chunk_id}")
            print(f"  Level: {result.level}")
            print(f"  Model: {result.model}")
            print(f"  Score: {result.score:.4f}")
            print(f"  Method: {result.retrieval_method}")
            print(f"  Text: {result.text[:200]}...")
        
        # Close connections
        hybrid_retriever.close()
        
    except Exception as e:
        logger.error(f"Example execution failed: {e}")
        print(f"Error: {e}")


if __name__ == "__main__":
    main()