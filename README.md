# Hierarchical RAG Embedding and Storage Pipeline

A comprehensive Python pipeline for processing hierarchical insurance policy data, generating embeddings using multiple AI models, and storing results in MongoDB Atlas for RAG (Retrieval-Augmented Generation) applications.

## Features

- **Hierarchical Data Processing**: Handles policy, section, clause, and sentence-level chunks
- **Multi-Model Embeddings**: Supports industry-bert-insurance, OpenAI, and Voyage AI models
- **MongoDB Atlas Integration**: Optimized storage with vector search capabilities
- **Batch Processing**: Efficient handling of large datasets
- **Error Handling**: Robust error handling and retry mechanisms
- **Modular Design**: Clean, extensible architecture

## Project Structure

```
bjajaj/
├── vectorbd.py              # Main pipeline implementation
├── requirements.txt         # Python dependencies
├── env_template.txt         # Environment variables template
├── README.md               # This file
└── data/                   # Hierarchical data folders
    ├── policy/             # Document-level chunks
    ├── section/            # Section-level chunks  
    ├── clause/             # Clause-level chunks
    └── sentence/           # Sentence-level chunks
```

## Setup Instructions

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Environment Configuration

Create a `.env` file based on `env_template.txt`:

```bash
# MongoDB Atlas Configuration
MONGODB_URI=mongodb+srv://username:password@cluster.mongodb.net/
DATABASE_NAME=insurance_rag
COLLECTION_NAME=policy_chunks

# OpenAI Configuration
OPENAI_API_KEY=your_openai_api_key_here

# Voyage AI Configuration
VOYAGE_API_KEY=your_voyage_api_key_here

# Hugging Face Configuration (for industry-bert-insurance)
HUGGINGFACE_TOKEN=your_huggingface_token_here

# Batch Processing Configuration
BATCH_SIZE=100
MAX_RETRIES=3
```

### 3. MongoDB Atlas Setup

1. Create a MongoDB Atlas cluster
2. Create a database named `insurance_rag`
3. Create a collection named `policy_chunks`
4. Set up vector search indexes (see Vector Indexing section)

### 4. Data Preparation

Place your chunked text files in the appropriate folders:
- `data/policy/` - Policy-level documents
- `data/section/` - Section-level chunks
- `data/clause/` - Clause-level chunks  
- `data/sentence/` - Sentence-level chunks

## Usage

### Basic Usage

```python
from vectorbd import HierarchicalRAGPipeline

# Initialize pipeline
pipeline = HierarchicalRAGPipeline(data_root="data")

# Run complete pipeline
results = pipeline.run_full_pipeline()

# Print results
print(f"Status: {results['status']}")
print(f"Processed: {results['processed_chunks']} chunks")
```

### Advanced Usage

```python
from vectorbd import ChunkLoader, EmbeddingGenerator, MongoDBStorage

# Load chunks from specific level
loader = ChunkLoader("data")
policy_chunks = loader.load_chunks_from_level("policy")

# Generate embeddings with specific model
generator = EmbeddingGenerator()
embeddings = generator.generate_embedding(text, "text-embedding-3-large")

# Custom MongoDB operations
storage = MongoDBStorage()
documents = [storage.create_document(chunk, model, embedding)]
storage.batch_insert(documents)
```

### Command Line Usage

```bash
python vectorbd.py
```

## Architecture

### Core Components

1. **ChunkLoader**: Loads hierarchical chunks from filesystem
   - Supports multiple file formats
   - Infers parent-child relationships
   - Extracts metadata

2. **EmbeddingGenerator**: Multi-model embedding generation
   - industry-bert-insurance-v0.1 (Hugging Face)
   - text-embedding-3-large (OpenAI)
   - voyage-lite-02-instruct (Voyage AI)

3. **MongoDBStorage**: MongoDB Atlas integration
   - Batch operations for efficiency
   - Vector search index management
   - Error handling and retries

4. **HierarchicalRAGPipeline**: Main orchestrator
   - Coordinates all components
   - Provides progress tracking
   - Generates processing reports

### Data Model

Each MongoDB document follows this structure:

```json
{
  "chunk_id": "section_foo23",
  "level": "section", 
  "model": "voyage-lite-02-instruct",
  "embedding": [0.10, 1.04, ...],
  "text": "SECTION B) DEFINITIONS - STANDARD DEFINITIONS. ...",
  "parent_id": "policy_xyz01",
  "source_file": "data/section/section_foo23.txt",
  "metadata": {
    "document_id": "policy_xyz01",
    "section_name": "DEFINITIONS",
    "file_size": 1024,
    "text_length": 256
  },
  "created_at": "2025-01-07T23:05:00",
  "embedding_dimensions": 1024
}
```

## Vector Indexing

The pipeline automatically configures vector search indexes for MongoDB Atlas:

### Index Specifications

1. **industry_bert_vector_index**
   - Dimensions: 384
   - Similarity: cosine
   - Filter: model field

2. **openai_vector_index**
   - Dimensions: 3072
   - Similarity: cosine
   - Filter: model field

3. **voyage_vector_index**
   - Dimensions: 1024
   - Similarity: cosine
   - Filter: model field

### Manual Index Creation

If automatic indexing fails, create indexes manually in Atlas:

1. Go to Atlas Search in your cluster
2. Create Search Index
3. Use JSON Editor with the configurations from the code

## Performance Considerations

- **Batch Size**: Adjust `BATCH_SIZE` based on your data size and memory
- **API Limits**: Be aware of rate limits for OpenAI and Voyage AI
- **Memory Usage**: Large embeddings may require memory optimization
- **Network**: Ensure stable connection to MongoDB Atlas

## Error Handling

The pipeline includes comprehensive error handling:

- **Connection Failures**: Automatic retry with exponential backoff
- **API Errors**: Graceful degradation when models are unavailable
- **Data Validation**: Skips invalid or empty files
- **Batch Failures**: Continues processing despite individual failures

## Monitoring and Logging

- **Progress Tracking**: Real-time progress bars with tqdm
- **Detailed Logging**: Configurable logging levels
- **Sample Verification**: Automatic sample document display
- **Performance Metrics**: Processing time and success rates

## Extending the Pipeline

### Adding New Models

```python
def _init_custom_model(self):
    # Initialize your custom model
    return model

def _generate_custom_embedding(self, text, model):
    # Generate embedding with custom model
    return embedding.tolist()
```

### Custom Metadata Extraction

```python
def _extract_custom_metadata(self, file_path, text):
    # Extract domain-specific metadata
    return metadata_dict
```

### Additional Storage Backends

```python
class CustomStorage:
    def __init__(self):
        # Initialize custom storage
        pass
    
    def store_embeddings(self, documents):
        # Implement custom storage logic
        pass
```

## Troubleshooting

### Common Issues

1. **MongoDB Connection Failed**
   - Check MONGODB_URI format
   - Verify network access to Atlas
   - Confirm database/collection names

2. **API Key Errors**
   - Verify API keys in .env file
   - Check API quotas and limits
   - Ensure proper permissions

3. **Memory Issues**
   - Reduce batch size
   - Process levels separately
   - Consider streaming for large files

4. **Embedding Failures**
   - Check text length limits
   - Verify model availability
   - Review API documentation

### Debug Mode

Enable debug logging:

```python
import logging
logging.getLogger().setLevel(logging.DEBUG)
```

## Contributing

1. Fork the repository
2. Create feature branch
3. Add tests for new functionality
4. Submit pull request

## License

This project is licensed under the MIT License.

## Query Processing & Semantic Retrieval Engine

The system now includes a comprehensive Query Processing & Semantic Retrieval Engine that:

### Features

- **Structured Query Extraction**: Uses OpenAI LLM to extract demographic, medical, geographic, and policy information from natural language queries
- **Hybrid Retrieval**: Combines dense semantic search, sparse keyword search, and metadata filtering
- **Multi-Vector Search**: Searches across all three embedding models simultaneously
- **Intelligent Result Fusion**: Combines and ranks results from multiple retrieval methods
- **Pattern Analysis**: Analyzes query patterns for insights and optimization

### Usage

```python
from query_retrieval_pipeline import QueryRetrievalPipeline

# Initialize pipeline
pipeline = QueryRetrievalPipeline()

# Process a query
result = pipeline.process_query("46M, knee surgery, Pune, 3-month policy")

# Access extracted information
extracted_info = result['extracted_information']
retrieval_results = result['retrieval_results']

# Batch processing
queries = ["46M, knee surgery, Pune", "32F, MRI scan, Mumbai"]
batch_results = pipeline.batch_process_queries(queries)

# Analyze query patterns
analysis = pipeline.analyze_query_patterns()
```

### Query Processing Components

1. **InsuranceQueryProcessor** (`insurance_query_processor.py`)
   - Extracts structured information using OpenAI GPT-4
   - Supports demographic, medical, geographic, and policy data
   - Generates semantic and keyword queries for retrieval

2. **HybridRetriever** (`hybrid_retriever.py`)
   - Dense retrieval across multiple vector stores
   - Sparse retrieval using TF-IDF and BM25-like scoring
   - Metadata filtering and intelligent result fusion

3. **Complete Pipeline** (`query_retrieval_pipeline.py`)
   - End-to-end query processing and retrieval
   - Batch processing capabilities
   - Query pattern analysis and insights

### Testing

Run the mock test suite without API keys:

```bash
python test_query_retrieval.py
```

This will demonstrate all functionality using mock components.

### Example Query Processing

Input: `"46M, knee surgery, Pune, 3-month policy"`

Extracted Information:
```json
{
  "demographic": {"age": 46, "gender": "male"},
  "medical": {"procedure": "knee surgery", "procedure_type": "surgery"},
  "geographic": {"location": "Pune", "region_code": "MH-02"},
  "policy": {"duration": "3 months", "policy_status": "new"},
  "semantic_query": "Insurance claim for 46 year old male, knee surgery in Pune, 3 month policy",
  "keyword_query": "knee surgery Pune male 46 insurance policy"
}
```

## Support

For issues and questions:
1. Check the troubleshooting section
2. Review MongoDB Atlas documentation
3. Consult API provider documentation
4. Run the test suites for debugging
5. Create an issue with detailed error logs