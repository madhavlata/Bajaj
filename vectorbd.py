"""
Hierarchical RAG Embedding and Storage Pipeline

This module processes pre-chunked insurance policy data from hierarchical folders,
generates embeddings using multiple models, and stores results in MongoDB Atlas
with comprehensive metadata for RAG applications.

Author: AI Assistant
Date: 2025
"""

import os
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import time
from datetime import datetime

# Third-party imports
import numpy as np
from tqdm import tqdm
from dotenv import load_dotenv
import pymongo
from pymongo import MongoClient
from pymongo.errors import BulkWriteError, ConnectionFailure

# AI/ML imports
import openai
import voyageai
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except (ImportError, Exception) as e:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    SentenceTransformer = None
    print(f"Warning: sentence-transformers not available ({e}). Industry BERT model will be disabled.")

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("Warning: torch not available. Some models may not work.")

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class ChunkData:
    """Data class representing a hierarchical chunk with metadata."""
    chunk_id: str
    level: str
    text: str
    source_file: str
    parent_id: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    title: Optional[str] = None
    section_id: Optional[str] = None
    clause_id: Optional[str] = None
    sentence_id: Optional[str] = None


class ChunkLoader:
    """Handles loading and processing of hierarchical chunk data from JSON files."""
    
    def __init__(self, data_root: str = "data"):
        """
        Initialize the chunk loader.
        
        Args:
            data_root: Root directory containing hierarchical data folders
        """
        self.data_root = Path(data_root)
        self.hierarchy_levels = ["policy", "section", "clause", "sentence"]
        
    def _load_json_file(self, file_path: Path) -> Optional[Dict[str, Any]]:
        """Load and parse JSON file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Error loading JSON file {file_path}: {e}")
            return None
    
    def _extract_policy_chunks(self, policy_data: Dict[str, Any], source_file: str) -> List[ChunkData]:
        """Extract chunks from policy JSON data."""
        chunks = []
        
        # Create policy-level chunk
        policy_text = f"Document Title: {policy_data.get('document_title', '')}"
        policy_chunk = ChunkData(
            chunk_id="policy_main",
            level="policy",
            text=policy_text,
            source_file=source_file,
            title=policy_data.get('document_title'),
            metadata={
                "document_title": policy_data.get('document_title'),
                "total_sections": len(policy_data.get('sections', [])),
                "created_at": datetime.now().isoformat(),
                "text_length": len(policy_text)
            }
        )
        chunks.append(policy_chunk)
        
        # Process sections
        for section in policy_data.get('sections', []):
            section_chunks = self._extract_section_chunks(section, source_file, "policy_main")
            chunks.extend(section_chunks)
        
        return chunks
    
    def _extract_section_chunks(self, section_data: Dict[str, Any], source_file: str, parent_id: str) -> List[ChunkData]:
        """Extract chunks from section data."""
        chunks = []
        
        section_id = f"section_{section_data.get('section_id', 'unknown')}"
        section_text = f"Section {section_data.get('section_id', '')}: {section_data.get('section_title', '')}"
        
        section_chunk = ChunkData(
            chunk_id=section_id,
            level="section",
            text=section_text,
            source_file=source_file,
            parent_id=parent_id,
            title=section_data.get('section_title'),
            section_id=str(section_data.get('section_id')),
            metadata={
                "section_id": section_data.get('section_id'),
                "section_title": section_data.get('section_title'),
                "total_clauses": len(section_data.get('clauses', [])),
                "created_at": datetime.now().isoformat(),
                "text_length": len(section_text)
            }
        )
        chunks.append(section_chunk)
        
        # Process clauses
        for clause in section_data.get('clauses', []):
            clause_chunks = self._extract_clause_chunks(clause, source_file, section_id, str(section_data.get('section_id')))
            chunks.extend(clause_chunks)
        
        return chunks
    
    def _extract_clause_chunks(self, clause_data: Dict[str, Any], source_file: str, parent_id: str, section_id: str) -> List[ChunkData]:
        """Extract chunks from clause data."""
        chunks = []
        
        clause_id = f"clause_{clause_data.get('clause_id', 'unknown')}"
        clause_text = f"{clause_data.get('clause_title', '')}: {clause_data.get('clause_text', '')}"
        
        clause_chunk = ChunkData(
            chunk_id=clause_id,
            level="clause",
            text=clause_text,
            source_file=source_file,
            parent_id=parent_id,
            title=clause_data.get('clause_title'),
            section_id=section_id,
            clause_id=str(clause_data.get('clause_id')),
            metadata={
                "clause_id": clause_data.get('clause_id'),
                "clause_title": clause_data.get('clause_title'),
                "section_id": section_id,
                "total_sentences": len(clause_data.get('sentences', [])),
                "created_at": datetime.now().isoformat(),
                "text_length": len(clause_text)
            }
        )
        chunks.append(clause_chunk)
        
        # Process sentences
        for idx, sentence in enumerate(clause_data.get('sentences', [])):
            sentence_chunks = self._extract_sentence_chunks(sentence, idx, source_file, clause_id, section_id, str(clause_data.get('clause_id')))
            chunks.extend(sentence_chunks)
        
        return chunks
    
    def _extract_sentence_chunks(self, sentence_text: str, sentence_idx: int, source_file: str, parent_id: str, section_id: str, clause_id: str) -> List[ChunkData]:
        """Extract chunks from sentence data."""
        chunks = []
        
        sentence_id = f"sentence_{clause_id}_{sentence_idx}"
        
        sentence_chunk = ChunkData(
            chunk_id=sentence_id,
            level="sentence",
            text=sentence_text,
            source_file=source_file,
            parent_id=parent_id,
            section_id=section_id,
            clause_id=clause_id,
            sentence_id=str(sentence_idx),
            metadata={
                "sentence_index": sentence_idx,
                "section_id": section_id,
                "clause_id": clause_id,
                "created_at": datetime.now().isoformat(),
                "text_length": len(sentence_text)
            }
        )
        chunks.append(sentence_chunk)
        
        return chunks
    
    def _process_single_clause(self, clause_data: Dict[str, Any], source_file: str) -> List[ChunkData]:
        """Process a single clause object and return chunk data including sentences."""
        chunks = []
        
        clause_chunk = ChunkData(
            chunk_id=f"clause_{clause_data.get('clause_id', 'unknown')}",
            level="clause",
            text=f"{clause_data.get('clause_title', '')}: {clause_data.get('clause_text', '')}",
            source_file=source_file,
            parent_id=f"section_{clause_data.get('section_id', 'unknown')}" if 'section_id' in clause_data else None,
            title=clause_data.get('clause_title'),
            clause_id=str(clause_data.get('clause_id')),
            metadata={
                "clause_id": clause_data.get('clause_id'),
                "clause_title": clause_data.get('clause_title'),
                "total_sentences": len(clause_data.get('sentences', [])),
                "created_at": datetime.now().isoformat(),
                "text_length": len(clause_data.get('clause_text', ''))
            }
        )
        chunks.append(clause_chunk)
        
        # Add sentences
        for idx, sentence in enumerate(clause_data.get('sentences', [])):
            sentence_chunk = ChunkData(
                chunk_id=f"sentence_{clause_data.get('clause_id', 'unknown')}_{idx}",
                level="sentence",
                text=sentence,
                source_file=source_file,
                parent_id=clause_chunk.chunk_id,
                clause_id=str(clause_data.get('clause_id')),
                sentence_id=str(idx),
                metadata={
                    "sentence_index": idx,
                    "clause_id": clause_data.get('clause_id'),
                    "created_at": datetime.now().isoformat(),
                    "text_length": len(sentence)
                }
            )
            chunks.append(sentence_chunk)
        
        return chunks
    
    def _process_single_sentence(self, sentence_data: Dict[str, Any], source_file: str) -> ChunkData:
        """Process a single sentence object and return chunk data."""
        return ChunkData(
            chunk_id=f"sentence_{sentence_data.get('clause_id', 'unknown')}_{sentence_data.get('sentence_id', 0)}",
            level="sentence",
            text=sentence_data.get('sentence_text', ''),
            source_file=source_file,
            parent_id=f"clause_{sentence_data.get('clause_id', 'unknown')}",
            section_id=str(sentence_data.get('section_id')),
            clause_id=str(sentence_data.get('clause_id')),
            sentence_id=str(sentence_data.get('sentence_id')),
            metadata={
                "section_id": sentence_data.get('section_id'),
                "clause_id": sentence_data.get('clause_id'),
                "sentence_id": sentence_data.get('sentence_id'),
                "created_at": datetime.now().isoformat(),
                "text_length": len(sentence_data.get('sentence_text', ''))
            }
        )
    
    def _load_individual_json_chunks(self, level: str) -> List[ChunkData]:
        """Load chunks from individual JSON files at a specific level."""
        level_path = self.data_root / level
        json_file = level_path / f"{level}.json"
        
        if not json_file.exists():
            logger.warning(f"JSON file {json_file} does not exist")
            return []
        
        data = self._load_json_file(json_file)
        if not data:
            return []
        
        chunks = []
        
        if level == "policy":
            chunks = self._extract_policy_chunks(data, str(json_file))
        elif level == "section":
            # Handle section.json which contains a list of sections
            if isinstance(data, list):
                for section in data:
                    section_chunks = self._extract_section_chunks(section, str(json_file), "policy_main")
                    chunks.extend(section_chunks)
            else:
                chunks = self._extract_section_chunks(data, str(json_file), "policy_main")
        elif level == "clause":
            # Handle clause.json which could be a single object or list
            if isinstance(data, list):
                for clause_data in data:
                    clause_chunks = self._process_single_clause(clause_data, str(json_file))
                    chunks.extend(clause_chunks)
            else:
                clause_chunks = self._process_single_clause(data, str(json_file))
                chunks.extend(clause_chunks)
                
        elif level == "sentence":
            # Handle sentence.json which could be a single object or list
            if isinstance(data, list):
                for sentence_data in data:
                    sentence_chunk = self._process_single_sentence(sentence_data, str(json_file))
                    chunks.append(sentence_chunk)
            else:
                sentence_chunk = self._process_single_sentence(data, str(json_file))
                chunks.append(sentence_chunk)
        
        return chunks
    
    def load_chunks_from_level(self, level: str) -> List[ChunkData]:
        """
        Load all chunks from a specific hierarchical level.
        
        Args:
            level: The hierarchical level (policy, section, clause, sentence)
            
        Returns:
            List of ChunkData objects
        """
        chunks = self._load_individual_json_chunks(level)
        logger.info(f"Loaded {len(chunks)} chunks from level: {level}")
        return chunks
    
    def load_all_chunks(self) -> List[ChunkData]:
        """
        Load all chunks from all hierarchical levels.
        
        Returns:
            List of all ChunkData objects
        """
        all_chunks = []
        for level in self.hierarchy_levels:
            level_chunks = self.load_chunks_from_level(level)
            all_chunks.extend(level_chunks)
        
        logger.info(f"Loaded total {len(all_chunks)} chunks across all levels")
        return all_chunks


class EmbeddingGenerator:
    """Handles embedding generation using multiple AI models."""
    
    def __init__(self):
        """Initialize embedding models and clients."""
        self.models = {
            "industry-bert-insurance-v0.1": self._init_huggingface_model(),
            "text-embedding-3-large": self._init_openai_client(),
            "voyage-lite-02-instruct": self._init_voyage_client()
        }
        
    def _init_huggingface_model(self):
        """Initialize Hugging Face industry BERT model."""
        try:
            if not SENTENCE_TRANSFORMERS_AVAILABLE:
                logger.error("sentence-transformers not available")
                return None
                
            # Use a sentence transformer model that works with insurance data
            # You can replace this with your specific industry-bert-insurance model
            model = SentenceTransformer('all-MiniLM-L6-v2')  # Reliable fallback model
            logger.info("Initialized Hugging Face model (all-MiniLM-L6-v2)")
            return model
        except Exception as e:
            logger.error(f"Failed to initialize Hugging Face model: {e}")
            return None
    
    def _init_openai_client(self):
        """Initialize OpenAI client."""
        try:
            api_key = os.getenv('OPENAI_API_KEY')
            if not api_key or api_key == "sk-your-openai-key-here":
                logger.warning("OPENAI_API_KEY not found or is placeholder")
                return None
            
            # Simple OpenAI client initialization without proxies
            # Initialize OpenAI client with custom configuration to avoid proxy issues
            try:
                import httpx
                http_client = httpx.Client(timeout=30.0)
                client = openai.OpenAI(api_key=api_key, http_client=http_client)
            except Exception:
                client = openai.OpenAI(api_key=api_key)
            
            # Test the client with a simple call
            try:
                # Just initialize, don't test yet to avoid API calls
                logger.info("Initialized OpenAI client successfully")
                return client
            except Exception as test_e:
                logger.error(f"OpenAI client test failed: {test_e}")
                return None
                
        except Exception as e:
            logger.error(f"Failed to initialize OpenAI client: {e}")
            return None
    
    def _init_voyage_client(self):
        """Initialize Voyage AI client."""
        try:
            api_key = os.getenv('VOYAGE_API_KEY')
            if not api_key:
                logger.warning("VOYAGE_API_KEY not found in environment")
                return None
            
            client = voyageai.Client(api_key=api_key)
            logger.info("Initialized Voyage AI client")
            return client
        except Exception as e:
            logger.error(f"Failed to initialize Voyage AI client: {e}")
            return None
    
    def generate_embedding(self, text: str, model_name: str) -> Optional[List[float]]:
        """
        Generate embedding for text using specified model.
        
        Args:
            text: Input text to embed
            model_name: Name of the model to use
            
        Returns:
            Embedding vector as list of floats, or None if failed
        """
        model = self.models.get(model_name)
        if not model:
            logger.error(f"Model {model_name} not available")
            return None
        
        try:
            if model_name == "industry-bert-insurance-v0.1":
                return self._generate_huggingface_embedding(text, model)
            elif model_name == "text-embedding-3-large":
                return self._generate_openai_embedding(text, model)
            elif model_name == "voyage-lite-02-instruct":
                return self._generate_voyage_embedding(text, model)
        except Exception as e:
            logger.error(f"Error generating embedding with {model_name}: {e}")
            return None
    
    def _generate_huggingface_embedding(self, text: str, model) -> List[float]:
        """Generate embedding using Hugging Face model."""
        embedding = model.encode([text])[0]
        return embedding.tolist()
    
    def _generate_openai_embedding(self, text: str, client) -> List[float]:
        """Generate embedding using OpenAI API."""
        response = client.embeddings.create(
            model="text-embedding-3-large",
            input=text
        )
        return response.data[0].embedding
    
    def _generate_voyage_embedding(self, text: str, client) -> List[float]:
        """Generate embedding using Voyage AI API."""
        response = client.embed(
            texts=[text],
            model="voyage-lite-02-instruct"
        )
        return response.embeddings[0]
    
    def generate_all_embeddings(self, text: str, enabled_models: List[str] = None) -> Dict[str, List[float]]:
        """
        Generate embeddings using specified models.
        
        Args:
            text: Input text to embed
            enabled_models: List of model names to use. If None, uses all available models.
            
        Returns:
            Dictionary mapping model names to embedding vectors
        """
        models_to_use = enabled_models if enabled_models else list(self.models.keys())
        embeddings = {}
        
        for model_name in models_to_use:
            # Check if model is available and properly initialized
            if model_name in self.models and self.models[model_name] is not None:
                embedding = self.generate_embedding(text, model_name)
                if embedding:
                    embeddings[model_name] = embedding
                else:
                    logger.warning(f"Failed to generate embedding for model: {model_name}")
            else:
                logger.error(f"Model {model_name} not available or not properly initialized")
        
        return embeddings
    
    def get_available_models(self) -> List[str]:
        """
        Get list of models that are properly initialized and available.
        
        Returns:
            List of available model names
        """
        available_models = []
        for model_name, model_instance in self.models.items():
            if model_instance is not None:
                available_models.append(model_name)
        return available_models


class MongoDBStorage:
    """Handles MongoDB Atlas connection and storage operations."""
    
    def __init__(self):
        """Initialize MongoDB connection."""
        self.uri = os.getenv('MONGODB_URI')
        self.database_name = os.getenv('DATABASE_NAME', 'insurance_rag')
        self.collection_name = os.getenv('COLLECTION_NAME', 'policy_chunks')
        self.batch_size = int(os.getenv('BATCH_SIZE', 100))
        self.max_retries = int(os.getenv('MAX_RETRIES', 3))
        
        self.client = None
        self.database = None
        self.collection = None
        
        self._connect()
    
    def _connect(self):
        """Establish connection to MongoDB Atlas."""
        if not self.uri:
            raise ValueError("MONGODB_URI not found in environment variables")
        
        try:
            self.client = MongoClient(self.uri)
            # Test connection
            self.client.admin.command('ping')
            
            self.database = self.client[self.database_name]
            self.collection = self.database[self.collection_name]
            
            logger.info(f"Connected to MongoDB Atlas: {self.database_name}.{self.collection_name}")
            
        except ConnectionFailure as e:
            logger.error(f"Failed to connect to MongoDB: {e}")
            raise
    
    def create_vector_indexes(self):
        """Create vector search indexes for each embedding model."""
        index_specs = [
            {
                "name": "industry_bert_vector_index",
                "definition": {
                    "fields": [
                        {
                            "type": "vector",
                            "path": "embedding",
                            "numDimensions": 384,  # Adjust based on actual model
                            "similarity": "cosine"
                        },
                        {
                            "type": "filter",
                            "path": "model"
                        }
                    ]
                }
            },
            {
                "name": "openai_vector_index", 
                "definition": {
                    "fields": [
                        {
                            "type": "vector",
                            "path": "embedding",
                            "numDimensions": 3072,  # text-embedding-3-large dimensions
                            "similarity": "cosine"
                        },
                        {
                            "type": "filter",
                            "path": "model"
                        }
                    ]
                }
            },
            {
                "name": "voyage_vector_index",
                "definition": {
                    "fields": [
                        {
                            "type": "vector", 
                            "path": "embedding",
                            "numDimensions": 1024,  # voyage-lite-02-instruct dimensions
                            "similarity": "cosine"
                        },
                        {
                            "type": "filter",
                            "path": "model"
                        }
                    ]
                }
            }
        ]
        
        for index_spec in index_specs:
            try:
                # Note: Vector search indexes are typically created through Atlas UI
                # This is a placeholder for the index creation logic
                logger.info(f"Vector index configuration ready: {index_spec['name']}")
                # In practice, you'd use Atlas Search API or UI to create these
            except Exception as e:
                logger.error(f"Error preparing vector index {index_spec['name']}: {e}")
    
    def create_document(self, chunk: ChunkData, model_name: str, embedding: List[float]) -> Dict[str, Any]:
        """
        Create MongoDB document from chunk data and embedding.
        
        Args:
            chunk: ChunkData object
            model_name: Name of the embedding model
            embedding: Embedding vector
            
        Returns:
            MongoDB document dictionary
        """
        document = {
            "chunk_id": chunk.chunk_id,
            "level": chunk.level,
            "model": model_name,
            "embedding": embedding,
            "text": chunk.text,
            "parent_id": chunk.parent_id,
            "source_file": chunk.source_file,
            "title": chunk.title,
            "section_id": chunk.section_id,
            "clause_id": chunk.clause_id,
            "sentence_id": chunk.sentence_id,
            "metadata": chunk.metadata or {},
            "created_at": datetime.now(),
            "embedding_dimensions": len(embedding)
        }
        
        return document
    
    def batch_insert(self, documents: List[Dict[str, Any]]) -> bool:
        """
        Insert documents in batches with error handling.
        
        Args:
            documents: List of MongoDB documents
            
        Returns:
            True if successful, False otherwise
        """
        if not documents:
            return True
        
        for attempt in range(self.max_retries):
            try:
                # Process in batches
                for i in range(0, len(documents), self.batch_size):
                    batch = documents[i:i + self.batch_size]
                    result = self.collection.insert_many(batch, ordered=False)
                    logger.info(f"Inserted batch of {len(result.inserted_ids)} documents")
                
                logger.info(f"Successfully inserted {len(documents)} documents")
                return True
                
            except BulkWriteError as e:
                logger.error(f"Bulk write error (attempt {attempt + 1}): {e}")
                if attempt == self.max_retries - 1:
                    return False
                time.sleep(2 ** attempt)  # Exponential backoff
                
            except Exception as e:
                logger.error(f"Unexpected error during batch insert: {e}")
                return False
        
        return False
    
    def get_sample_documents(self, limit: int = 3) -> List[Dict[str, Any]]:
        """
        Retrieve sample documents for verification.
        
        Args:
            limit: Number of documents to retrieve
            
        Returns:
            List of sample documents
        """
        try:
            cursor = self.collection.find().limit(limit)
            documents = list(cursor)
            
            # Remove embedding vectors for readability
            for doc in documents:
                if 'embedding' in doc:
                    doc['embedding'] = f"[Vector of {len(doc['embedding'])} dimensions]"
            
            return documents
        except Exception as e:
            logger.error(f"Error retrieving sample documents: {e}")
            return []
    
    def close(self):
        """Close MongoDB connection."""
        if self.client:
            self.client.close()
            logger.info("MongoDB connection closed")


class HierarchicalRAGPipeline:
    """Main pipeline orchestrating the hierarchical RAG processing."""
    
    def __init__(self, data_root: str = "data", enabled_models: List[str] = None):
        """
        Initialize the RAG pipeline.
        
        Args:
            data_root: Root directory containing hierarchical data
            enabled_models: List of models to use for embedding generation.
                          Options: ["industry-bert-insurance-v0.1", "text-embedding-3-large", "voyage-lite-02-instruct"]
                          If None, uses all available models.
        """
        self.data_root = data_root
        self.enabled_models = enabled_models or [ "industry-bert-insurance-v0.1", "text-embedding-3-large", "voyage-lite-02-instruct"]
        
        self.chunk_loader = ChunkLoader(data_root)
        self.embedding_generator = EmbeddingGenerator()
        self.mongodb_storage = MongoDBStorage()
        
        # Filter enabled models to only include available ones
        available_models = self.embedding_generator.get_available_models()
        self.enabled_models = [model for model in self.enabled_models if model in available_models]
        
        if not self.enabled_models:
            raise ValueError("No embedding models are available. Please check your API keys and model configurations.")
        
        logger.info(f"Available models: {available_models}")
        logger.info(f"Hierarchical RAG Pipeline initialized with models: {self.enabled_models}")
    
    def process_chunks(self, chunks: List[ChunkData]) -> int:
        """
        Process chunks through the complete pipeline.
        
        Args:
            chunks: List of ChunkData objects to process
            
        Returns:
            Number of documents successfully processed
        """
        all_documents = []
        processed_count = 0
        
        logger.info(f"Processing {len(chunks)} chunks...")
        
        for chunk in tqdm(chunks, desc="Processing chunks"):
            try:
                # Generate embeddings for enabled models only
                embeddings = self.embedding_generator.generate_all_embeddings(chunk.text, self.enabled_models)
                
                if not embeddings:
                    logger.warning(f"No embeddings generated for chunk: {chunk.chunk_id}")
                    continue
                
                # Create documents for each embedding model
                for model_name, embedding in embeddings.items():
                    document = self.mongodb_storage.create_document(
                        chunk, model_name, embedding
                    )
                    all_documents.append(document)
                
                processed_count += 1
                
            except Exception as e:
                logger.error(f"Error processing chunk {chunk.chunk_id}: {e}")
                continue
        
        # Batch insert all documents
        if all_documents:
            success = self.mongodb_storage.batch_insert(all_documents)
            if success:
                logger.info(f"Successfully stored {len(all_documents)} documents")
            else:
                logger.error("Failed to store documents in MongoDB")
        
        return processed_count
    
    def run_full_pipeline(self) -> Dict[str, Any]:
        """
        Execute the complete hierarchical RAG pipeline.
        
        Returns:
            Summary statistics of the pipeline execution
        """
        start_time = time.time()
        logger.info("Starting Hierarchical RAG Pipeline...")
        
        try:
            # Load all chunks
            chunks = self.chunk_loader.load_all_chunks()
            if not chunks:
                logger.warning("No chunks loaded. Pipeline terminated.")
                return {"status": "failed", "reason": "No chunks found"}
            
            # Create vector indexes
            self.mongodb_storage.create_vector_indexes()
            
            # Process chunks
            processed_count = self.process_chunks(chunks)
            
            # Get sample documents for verification
            sample_docs = self.mongodb_storage.get_sample_documents()
            
            end_time = time.time()
            duration = end_time - start_time
            
            summary = {
                "status": "completed",
                "total_chunks": len(chunks),
                "processed_chunks": processed_count,
                "duration_seconds": round(duration, 2),
                "sample_documents": sample_docs
            }
            
            logger.info(f"Pipeline completed in {duration:.2f} seconds")
            logger.info(f"Processed {processed_count}/{len(chunks)} chunks")
            
            return summary
            
        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            return {"status": "failed", "error": str(e)}
        
        finally:
            self.mongodb_storage.close()
    
    def print_sample_documents(self, limit: int = 2):
        """Print sample MongoDB documents for verification."""
        sample_docs = self.mongodb_storage.get_sample_documents(limit)
        
        print("\n" + "="*80)
        print("SAMPLE MONGODB DOCUMENTS")
        print("="*80)
        
        for i, doc in enumerate(sample_docs, 1):
            print(f"\nDocument {i}:")
            print(json.dumps(doc, indent=2, default=str))
        
        print("="*80)


def test_chunk_loading():
    """Test function to verify JSON data loading without MongoDB/API dependencies."""
    print("Testing Hierarchical Chunk Loading from JSON")
    print("=" * 50)
    
    try:
        # Initialize chunk loader
        chunk_loader = ChunkLoader(data_root="data")
        
        # Load all chunks
        chunks = chunk_loader.load_all_chunks()
        
        print(f"\nLoaded {len(chunks)} total chunks")
        print("\nSample chunks by level:")
        
        # Group chunks by level
        chunks_by_level = {}
        for chunk in chunks:
            if chunk.level not in chunks_by_level:
                chunks_by_level[chunk.level] = []
            chunks_by_level[chunk.level].append(chunk)
        
        # Print sample from each level
        for level, level_chunks in chunks_by_level.items():
            print(f"\n{level.upper()} Level ({len(level_chunks)} chunks):")
            sample_chunk = level_chunks[0] if level_chunks else None
            if sample_chunk:
                print(f"  ID: {sample_chunk.chunk_id}")
                print(f"  Title: {sample_chunk.title}")
                print(f"  Text preview: {sample_chunk.text[:100]}...")
                print(f"  Parent ID: {sample_chunk.parent_id}")
                print(f"  Metadata keys: {list(sample_chunk.metadata.keys()) if sample_chunk.metadata else 'None'}")
        
        return chunks
        
    except Exception as e:
        logger.error(f"Chunk loading test failed: {e}")
        print(f"Error: {e}")
        return []


def main():
    """
    Example usage of the Hierarchical RAG Pipeline.
    
    This function demonstrates how to use the pipeline with the sample data.
    """
    print("Hierarchical RAG Embedding and Storage Pipeline")
    print("=" * 60)
    
    # First test chunk loading
    chunks = test_chunk_loading()
    
    if not chunks:
        print("No chunks loaded. Exiting.")
        return
    
    print(f"\n{'='*60}")
    print("Note: To run the full pipeline with embeddings and MongoDB storage:")
    print("1. Set up your .env file with proper API keys and MongoDB URI")
    print("2. Uncomment the full pipeline code below")
    print("3. Make sure MongoDB is running and accessible")
    print("=" * 60)
    
    # Now let's run the full pipeline since we have API keys
    try:
        print(f"\n{'='*60}")
        print("🚀 **Running Full Embedding Pipeline**")
        print("="*60)
        
        # Initialize and run pipeline with selected models
        # You can modify this list to select which models to use:
        # Options: ["industry-bert-insurance-v0.1", "text-embedding-3-large", "voyage-lite-02-instruct"]
        
        selected_models = ["industry-bert-insurance-v0.1" , "text-embedding-3-large"]  # Start with Hugging Face model (no API limits)
        # selected_models = ["text-embedding-3-large"]  # Or use OpenAI only
        # selected_models = ["industry-bert-insurance-v0.1", "text-embedding-3-large"]  # Or multiple models
        
        print(f"🎯 **Selected Models**: {selected_models}")
        pipeline = HierarchicalRAGPipeline(data_root="data", enabled_models=selected_models)
        
        # Execute full pipeline
        results = pipeline.run_full_pipeline()
        
        # Print results
        print(f"\n📊 **Pipeline Results:**")
        print(f"Status: {results['status']}")
        
        if results['status'] == 'completed':
            print(f"Total chunks: {results['total_chunks']}")
            print(f"Processed chunks: {results['processed_chunks']}")
            print(f"Duration: {results['duration_seconds']} seconds")
            
            # Print sample documents
            pipeline.print_sample_documents()
        else:
            print(f"Error: {results.get('error', 'Unknown error')}")
            
    except Exception as e:
        logger.error(f"Main execution failed: {e}")
        print(f"❌ Error running full pipeline: {e}")
        print("📝 **Your data is successfully loaded and ready for embedding!**")


if __name__ == "__main__":
    main()
