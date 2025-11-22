"""
Flask API for Insurance Policy Question Answering
Integrates PDF extraction, vector embedding, and reasoning pipeline

Author: AI Assistant
Date: 2025
"""

import os
import sys
import json
import logging
import tempfile
import shutil
import traceback
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional

from flask import Flask, request, jsonify
from functools import wraps
import requests

# Import CORS with error handling
try:
    from flask_cors import CORS
    cors_available = True
except ImportError:
    cors_available = False
    logger.warning("⚠️ flask-cors not available, CORS not enabled")

# Configure logging first
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Enable CORS for production deployment
if cors_available:
    CORS(app, origins="*", methods=["GET", "POST", "OPTIONS"], 
         allow_headers=["Content-Type", "Authorization", "Accept"])
    logger.info("✅ CORS enabled")
else:
    logger.warning("⚠️ CORS not enabled - flask-cors not available")

# Global configuration
TEMP_DB_NAME = "temp_insurance"
TEMP_DATA_DIR = "temp_data"

# Authentication configuration
def require_auth(f):
    """
    Decorator to require Bearer token authentication.
    Expects Authorization header with format: Bearer <token>
    """
    @wraps(f)
    def decorated_function(*args, **kwargs):
        auth_header = request.headers.get('Authorization')
        
        if not auth_header:
            logger.warning("Missing Authorization header")
            return jsonify({
                "error": "Missing Authorization header",
                "message": "Please provide Authorization: Bearer <token>"
            }), 401
        
        if not auth_header.startswith('Bearer '):
            logger.warning("Invalid Authorization header format")
            return jsonify({
                "error": "Invalid Authorization header format",
                "message": "Authorization header must start with 'Bearer '"
            }), 401
        
        token = auth_header.split('Bearer ', 1)[1]
        expected_token = os.getenv('API_AUTH_TOKEN')
        
        if not expected_token:
            logger.error("API_AUTH_TOKEN not configured")
            return jsonify({
                "error": "Server configuration error",
                "message": "Authentication not properly configured"
            }), 500
        
        if token != expected_token:
            logger.warning(f"Invalid token provided: {token[:20]}...")
            return jsonify({
                "error": "Invalid token",
                "message": "The provided authentication token is invalid"
            }), 401
        
        logger.info("Authentication successful")
        return f(*args, **kwargs)
    
    return decorated_function

# Import modules with error handling
try:
    from extract2 import process_pdf_source, base_dirs
    extract2_available = True
    logger.info("✅ extract2 imported successfully")
except ImportError as e:
    logger.error(f"❌ Failed to import extract2: {e}")
    extract2_available = False
    process_pdf_source = None
    base_dirs = None

try:
    from vectorbd import HierarchicalRAGPipeline, ChunkLoader
    logger.info("✅ vectorbd imported successfully")
except ImportError as e:
    logger.error(f"❌ Failed to import vectorbd: {e}")
    HierarchicalRAGPipeline = None

try:
    from insurance_query_processor import InsuranceQueryProcessor
    logger.info("✅ insurance_query_processor imported successfully")
except ImportError as e:
    logger.error(f"❌ Failed to import insurance_query_processor: {e}")
    InsuranceQueryProcessor = None

try:
    from query_retrieval_pipeline import QueryRetrievalPipeline
    logger.info("✅ query_retrieval_pipeline imported successfully")
except ImportError as e:
    logger.error(f"❌ Failed to import query_retrieval_pipeline: {e}")
    QueryRetrievalPipeline = None

try:
    from multi_llm_reasoning_pipeline import MultiLLMReasoningPipeline
    logger.info("✅ multi_llm_reasoning_pipeline imported successfully")
except ImportError as e:
    logger.error(f"❌ Failed to import multi_llm_reasoning_pipeline: {e}")
    MultiLLMReasoningPipeline = None


class TemporaryInsurancePipeline:
    """
    Temporary pipeline for processing insurance documents and answering questions.
    Uses temporary MongoDB database and cleans up after processing.
    """
    
    def __init__(self):
        """Initialize the temporary pipeline."""
        self.temp_data_path = Path(TEMP_DATA_DIR)
        self.temp_data_path.mkdir(exist_ok=True)
        
        # Initialize components
        self.rag_pipeline = None
        self.query_processor = None
        self.retrieval_pipeline = None
        self.reasoning_pipeline = None
        
        logger.info("Temporary Insurance Pipeline initialized")
    
    def setup_temp_directories(self):
        """Setup temporary data directories."""
        # Create temporary data structure
        temp_dirs = {
            "policy": self.temp_data_path / "policy",
            "section": self.temp_data_path / "section", 
            "clause": self.temp_data_path / "clause",
            "sentence": self.temp_data_path / "sentence"
        }
        
        for dir_path in temp_dirs.values():
            dir_path.mkdir(exist_ok=True)
        
        return temp_dirs
    
    def download_and_extract_pdf(self, pdf_url: str) -> Dict[str, Any]:
        """
        Download PDF from URL and extract hierarchical structure.
        
        Args:
            pdf_url: URL to the PDF document
            
        Returns:
            Dictionary with extraction results
        """
        if not extract2_available:
            return {
                "status": "error", 
                "message": "PDF extraction module not available"
            }
            
        try:
            logger.info(f"Downloading PDF from: {pdf_url}")
            
            # Download PDF to temporary file
            response = requests.get(pdf_url, stream=True, timeout=60)
            response.raise_for_status()
            
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                for chunk in response.iter_content(chunk_size=8192):
                    tmp_file.write(chunk)
                temp_pdf_path = tmp_file.name
            
            logger.info("PDF downloaded successfully")
            
            # Setup temporary directories
            temp_dirs = self.setup_temp_directories()
            
            # Temporarily update base_dirs for extract2.py
            original_base_dirs = base_dirs.copy()
            base_dirs.update({
                "policy": str(temp_dirs["policy"]) + "/",
                "section": str(temp_dirs["section"]) + "/",
                "clause": str(temp_dirs["clause"]) + "/", 
                "sentence": str(temp_dirs["sentence"]) + "/"
            })
            
            try:
                # Process PDF using extract2.py
                logger.info("Starting PDF extraction...")
                process_pdf_source(temp_pdf_path, out_basename="policy")
                logger.info("PDF extraction completed")
                
                # Load and validate extracted data
                extraction_results = self._validate_extraction_results(temp_dirs)
                
                return {
                    "status": "success",
                    "message": "PDF extracted successfully",
                    "results": extraction_results
                }
                
            finally:
                # Restore original base_dirs
                base_dirs.update(original_base_dirs)
                # Clean up temporary PDF
                try:
                    os.remove(temp_pdf_path)
                except Exception:
                    pass
                    
        except Exception as e:
            logger.error(f"Error in PDF download/extraction: {e}")
            logger.error(traceback.format_exc())
            return {
                "status": "error", 
                "message": f"PDF processing failed: {str(e)}"
            }
    
    def _validate_extraction_results(self, temp_dirs: Dict[str, Path]) -> Dict[str, Any]:
        """Validate that extraction produced the expected files."""
        results = {}
        
        # Check each level
        for level, dir_path in temp_dirs.items():
            json_files = list(dir_path.glob("*.json"))
            if json_files:
                # Load the first JSON file found
                json_file = json_files[0]
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                if isinstance(data, list):
                    results[level] = {"count": len(data), "file": str(json_file)}
                elif isinstance(data, dict):
                    if level == "policy" and "sections" in data:
                        results[level] = {"count": len(data["sections"]), "file": str(json_file)}
                    else:
                        results[level] = {"count": 1, "file": str(json_file)}
                        
        logger.info(f"Extraction validation results: {results}")
        return results
    
    def create_embeddings(self) -> Dict[str, Any]:
        """
        Create vector embeddings for the extracted data in temporary database.
        
        Returns:
            Dictionary with embedding results
        """
        if not HierarchicalRAGPipeline:
            return {
                "status": "error",
                "message": "Vector embedding module not available"
            }
            
        try:
            logger.info("Starting embedding creation...")
            
            # Initialize RAG pipeline with temporary database
            self.rag_pipeline = HierarchicalRAGPipeline(
                data_root=str(self.temp_data_path),
                enabled_models=["all-MiniLM-L6-v2", "text-embedding-3-large"],
                db_name=TEMP_DB_NAME
            )
            
            # Run embedding pipeline
            results = self.rag_pipeline.run_full_pipeline()
            
            if results["status"] == "completed":
                logger.info(f"Embeddings created successfully: {results['processed_chunks']} chunks")
                return {
                    "status": "success",
                    "message": "Embeddings created successfully",
                    "chunks_processed": results["processed_chunks"],
                    "duration": results["duration_seconds"]
                }
            else:
                logger.error(f"Embedding creation failed: {results.get('error', 'Unknown error')}")
                return {
                    "status": "error",
                    "message": f"Embedding creation failed: {results.get('error', 'Unknown error')}"
                }
                
        except Exception as e:
            logger.error(f"Error in embedding creation: {e}")
            logger.error(traceback.format_exc())
            return {
                "status": "error",
                "message": f"Embedding creation failed: {str(e)}"
            }
    
    def initialize_query_components(self):
        """Initialize query processing components."""
        try:
            # Initialize query processor
            if InsuranceQueryProcessor:
                self.query_processor = InsuranceQueryProcessor()
            else:
                raise ImportError("InsuranceQueryProcessor not available")
            
            # Initialize retrieval pipeline with temporary database
            if QueryRetrievalPipeline:
                self.retrieval_pipeline = QueryRetrievalPipeline(
                    data_root=str(self.temp_data_path),
                    db_name=TEMP_DB_NAME
                )
            else:
                raise ImportError("QueryRetrievalPipeline not available")
            
            # Initialize reasoning pipeline
            if MultiLLMReasoningPipeline:
                self.reasoning_pipeline = MultiLLMReasoningPipeline()
            else:
                raise ImportError("MultiLLMReasoningPipeline not available")
            
            logger.info("Query processing components initialized")
            
        except Exception as e:
            logger.error(f"Error initializing query components: {e}")
            raise
    
    def process_questions(self, questions: List[str]) -> List[str]:
        """
        Process list of questions and return answers.
        
        Args:
            questions: List of questions to answer
            
        Returns:
            List of answers corresponding to questions
        """
        answers = []
        
        try:
            self.initialize_query_components()
            
            for i, question in enumerate(questions, 1):
                logger.info(f"Processing question {i}/{len(questions)}: {question[:100]}...")
                
                try:
                    # Step 1: Process query to extract structured information
                    query_info = self.query_processor.process_query(question)
                    
                    # Step 2: Retrieve relevant contexts
                    retrieval_results = self.retrieval_pipeline.process_query_with_retrieval(
                        question, query_info
                    )
                    
                    retrieved_contexts = retrieval_results.get("retrieved_contexts", [])
                    
                    # Step 3: Generate reasoning-based answer using o1-preview
                    answer = self._generate_reasoning_answer(question, retrieved_contexts)
                    
                    answers.append(answer)
                    logger.info(f"Question {i} processed successfully")
                    
                except Exception as e:
                    logger.error(f"Error processing question {i}: {e}")
                    logger.error(traceback.format_exc())
                    answers.append(f"Error processing question: {str(e)}")
            
            return answers
            
        except Exception as e:
            logger.error(f"Error in question processing: {e}")
            logger.error(traceback.format_exc())
            return [f"Error in question processing: {str(e)}"] * len(questions)
    
    def _generate_reasoning_answer(self, question: str, contexts: List[Dict[str, Any]]) -> str:
        """
        Generate answer using OpenAI's o1-preview reasoning model.
        
        Args:
            question: The question to answer
            contexts: Retrieved relevant contexts
            
        Returns:
            Generated answer
        """
        try:
            # Format contexts for prompt
            context_text = self._format_contexts_for_reasoning(contexts)
            
            # Create reasoning prompt
            reasoning_prompt = f"""
Based on the following insurance policy contexts, provide a comprehensive and accurate answer to the question.

QUESTION: {question}

RELEVANT POLICY CONTEXTS:
{context_text}

Please provide a direct, factual answer based solely on the information provided in the policy contexts. Include specific details such as time periods, percentages, amounts, and conditions where applicable.

If the information is not available in the provided contexts, state that clearly.
            """
            
            # Use o1-preview for reasoning
            import openai
            import httpx
            
            openai_key = os.getenv('OPENAI_API_KEY')
            if not openai_key:
                return "Error: OpenAI API key not configured"
            
            try:
                http_client = httpx.Client(timeout=60.0)
                client = openai.OpenAI(api_key=openai_key, http_client=http_client)
            except Exception:
                client = openai.OpenAI(api_key=openai_key)
            
            # Use o1-preview for complex reasoning
            response = client.chat.completions.create(
                model="o1-preview",  # OpenAI's reasoning model
                messages=[
                    {
                        "role": "user", 
                        "content": reasoning_prompt
                    }
                ],
                temperature=0.1
            )
            
            answer = response.choices[0].message.content.strip()
            return answer
            
        except Exception as e:
            logger.error(f"Error in reasoning answer generation: {e}")
            logger.error(traceback.format_exc())
            return f"Error generating answer: {str(e)}"
    
    def _format_contexts_for_reasoning(self, contexts: List[Dict[str, Any]]) -> str:
        """Format retrieved contexts for reasoning prompt."""
        if not contexts:
            return "No relevant contexts found."
        
        formatted_contexts = []
        for i, context in enumerate(contexts[:10], 1):  # Limit to top 10 contexts
            text = context.get('text', '')
            level = context.get('level', 'unknown')
            score = context.get('score', 0)
            
            formatted_contexts.append(
                f"Context {i} (Level: {level}, Relevance: {score:.3f}):\n{text}\n"
            )
        
        return "\n".join(formatted_contexts)
    
    def cleanup(self):
        """Clean up temporary data and database."""
        try:
            # Clean up temporary database
            if self.rag_pipeline and hasattr(self.rag_pipeline, 'mongodb_storage') and self.rag_pipeline.mongodb_storage:
                logger.info(f"Cleaning up temporary database: {TEMP_DB_NAME}")
                self.rag_pipeline.mongodb_storage.collection.drop()
                self.rag_pipeline.mongodb_storage.close()
            
            # Clean up temporary files
            if self.temp_data_path.exists():
                logger.info(f"Cleaning up temporary directory: {self.temp_data_path}")
                shutil.rmtree(self.temp_data_path, ignore_errors=True)
            
            logger.info("Cleanup completed successfully")
            
        except Exception as e:
            logger.error(f"Error during cleanup: {e}")


@app.route('/hackrx/run', methods=['POST'])
@require_auth
def process_insurance_query():
    """
    Main API endpoint for processing insurance policy questions.
    
    Expected JSON format:
    {
        "documents": "https://example.com/policy.pdf",
        "questions": ["Question 1", "Question 2", ...]
    }
    
    Returns:
    {
        "answers": ["Answer 1", "Answer 2", ...]
    }
    """
    try:
        logger.info("🚀 Received request to /hackrx/run")
        
        # Validate request
        if not request.is_json:
            logger.error("Request is not JSON")
            return jsonify({"error": "Request must be JSON"}), 400
        
        data = request.get_json()
        logger.info(f"Request data keys: {list(data.keys()) if data else 'None'}")
        
        # Validate required fields
        if "documents" not in data or "questions" not in data:
            logger.error(f"Missing required fields. Got: {list(data.keys()) if data else 'None'}")
            return jsonify({"error": "Missing required fields: 'documents' and 'questions'"}), 400
        
        pdf_url = data["documents"]
        questions = data["questions"]
        
        if not isinstance(questions, list) or not questions:
            logger.error(f"Invalid questions format: {type(questions)}")
            return jsonify({"error": "Questions must be a non-empty list"}), 400
        
        logger.info(f"Processing request with {len(questions)} questions")
        
        # Initialize temporary pipeline
        pipeline = TemporaryInsurancePipeline()
        
        try:
            # Step 1: Download and extract PDF
            logger.info("Step 1: Downloading and extracting PDF...")
            extraction_result = pipeline.download_and_extract_pdf(pdf_url)
            
            if extraction_result["status"] != "success":
                return jsonify({
                    "error": "PDF extraction failed",
                    "details": extraction_result["message"]
                }), 500
            
            # Step 2: Create embeddings
            logger.info("Step 2: Creating vector embeddings...")
            embedding_result = pipeline.create_embeddings()
            
            if embedding_result["status"] != "success":
                return jsonify({
                    "error": "Embedding creation failed", 
                    "details": embedding_result["message"]
                }), 500
            
            # Step 3: Process questions
            logger.info("Step 3: Processing questions...")
            answers = pipeline.process_questions(questions)
            
            # Step 4: Return results
            logger.info("Step 4: Returning results...")
            return jsonify({
                "answers": answers,
                "metadata": {
                    "questions_processed": len(questions),
                    "chunks_embedded": embedding_result.get("chunks_processed", 0),
                    "processing_time": datetime.now().isoformat()
                }
            })
            
        finally:
            # Always cleanup, even if there's an error
            logger.info("Performing cleanup...")
            pipeline.cleanup()
    
    except Exception as e:
        logger.error(f"Unexpected error in API endpoint: {e}")
        logger.error(traceback.format_exc())
        return jsonify({
            "error": "Internal server error",
            "details": str(e)
        }), 500


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    logger.info("Health check requested")
    return jsonify({
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "version": "1.0.0",
        "available_modules": {
            "extract2": extract2_available,
            "vectorbd": HierarchicalRAGPipeline is not None,
            "insurance_query_processor": InsuranceQueryProcessor is not None,
            "query_retrieval_pipeline": QueryRetrievalPipeline is not None,
            "multi_llm_reasoning_pipeline": MultiLLMReasoningPipeline is not None
        }
    })


@app.route('/', methods=['GET'])
def root():
    """Root endpoint."""
    return jsonify({
        "message": "Insurance Policy Question Answering API",
        "endpoints": {
            "POST /hackrx/run": "Main processing endpoint",
            "GET /health": "Health check endpoint"
        }
    })


@app.errorhandler(404)
def not_found(error):
    logger.warning(f"404 error: {request.url}")
    return jsonify({"error": "Endpoint not found", "url": request.url}), 404


@app.errorhandler(500)
def internal_error(error):
    logger.error(f"500 error: {error}")
    return jsonify({"error": "Internal server error"}), 500


if __name__ == '__main__':
    print("=" * 60)
    print("🚀 STARTING FLASK INSURANCE API")
    print("=" * 60)
    
    # Load environment variables
    try:
        from dotenv import load_dotenv
        load_dotenv()
        logger.info("✅ Environment variables loaded")
    except ImportError:
        logger.warning("⚠️ python-dotenv not available, using system environment")
    
    # Validate required environment variables
    required_env_vars = ['OPENAI_API_KEY', 'MONGODB_URI', 'API_AUTH_TOKEN']
    missing_vars = [var for var in required_env_vars if not os.getenv(var)]
    
    if missing_vars:
        logger.error(f"❌ Missing required environment variables: {missing_vars}")
        print(f"❌ Missing required environment variables: {missing_vars}")
        print("Please set these in your .env file or environment")
        sys.exit(1)
    else:
        logger.info("✅ All required environment variables found")
    
    # Show startup information
    port = int(os.getenv('PORT', 5000))
    debug_mode = os.getenv('FLASK_DEBUG', 'False').lower() == 'true'
    
    # Detect if running on Render or locally
    is_production = os.getenv('RENDER') is not None
    host_url = f"https://{os.getenv('RENDER_EXTERNAL_HOSTNAME')}" if is_production else f"http://localhost:{port}"
    
    print(f"📡 Server will start on: {host_url}")
    print(f"🔍 Debug mode: {debug_mode}")
    print(f"🌐 Environment: {'Production (Render)' if is_production else 'Development'}")
    print(f"📋 Available endpoints:")
    print(f"   • POST {host_url}/hackrx/run - Main processing endpoint (requires auth)")
    print(f"   • GET  {host_url}/health - Health check endpoint")
    print(f"   • GET  {host_url}/ - Root endpoint")
    print(f"🔐 Authentication: Bearer token required for /hackrx/run")
    print("=" * 60)
    
    # Run Flask app
    try:
        app.run(
            host='0.0.0.0',
            port=port,
            debug=debug_mode and not is_production,  # Disable debug in production
            threaded=True  # Enable threading for better performance
        )
    except Exception as e:
        logger.error(f"Failed to start Flask app: {e}")
        print(f"❌ Failed to start Flask app: {e}")
        sys.exit(1)
