#!/usr/bin/env python3
"""
Complete Hierarchical RAG System Integration

This script demonstrates the complete integration of:
1. Hierarchical RAG Embedding and Storage Pipeline (vectorbd.py)
2. Query Processing & Semantic Retrieval Engine

Author: AI Assistant
Date: 2025
"""

import os
import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Any, Optional

from vectorbd import HierarchicalRAGPipeline
from query_retrieval_pipeline import QueryRetrievalPipeline
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CompleteRAGSystem:
    """
    Complete RAG system integrating document processing and query retrieval.
    """
    
    def __init__(self, data_root: str = "data"):
        """
        Initialize the complete RAG system.
        
        Args:
            data_root: Root directory containing hierarchical data
        """
        self.data_root = data_root
        self.embedding_pipeline = None
        self.query_pipeline = None
        
        logger.info("Complete RAG System initializing...")
    
    def setup_document_pipeline(self) -> bool:
        """
        Set up and run the document embedding pipeline.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            logger.info("Setting up document embedding pipeline...")
            
            # Initialize hierarchical RAG pipeline
            self.embedding_pipeline = HierarchicalRAGPipeline(self.data_root)
            
            # Run the full embedding pipeline
            logger.info("Processing documents and generating embeddings...")
            results = self.embedding_pipeline.run_full_pipeline()
            
            if results['status'] == 'completed':
                logger.info(f"Document pipeline completed successfully:")
                logger.info(f"  - Processed {results['processed_chunks']} chunks")
                logger.info(f"  - Duration: {results['duration_seconds']} seconds")
                return True
            else:
                logger.error(f"Document pipeline failed: {results.get('error', 'Unknown error')}")
                return False
                
        except Exception as e:
            logger.error(f"Error setting up document pipeline: {e}")
            return False
    
    def setup_query_pipeline(self) -> bool:
        """
        Set up the query processing and retrieval pipeline.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            logger.info("Setting up query processing pipeline...")
            
            # Initialize query-retrieval pipeline
            self.query_pipeline = QueryRetrievalPipeline()
            
            logger.info("Query pipeline initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error setting up query pipeline: {e}")
            return False
    
    def process_query(self, query: str, k: int = 10) -> Dict[str, Any]:
        """
        Process a complete query through the RAG system.
        
        Args:
            query: Natural language query
            k: Number of results to return
            
        Returns:
            Complete RAG system response
        """
        if not self.query_pipeline:
            raise ValueError("Query pipeline not initialized. Run setup_query_pipeline() first.")
        
        try:
            logger.info(f"Processing query through complete RAG system: {query[:50]}...")
            
            # Process query through retrieval pipeline
            result = self.query_pipeline.process_query(query, k=k)
            
            # Enhance with RAG-specific processing
            enhanced_result = self._enhance_rag_response(result)
            
            logger.info(f"RAG system response generated with {len(enhanced_result['retrieval_results'])} results")
            return enhanced_result
            
        except Exception as e:
            logger.error(f"Error processing query: {e}")
            raise
    
    def _enhance_rag_response(self, retrieval_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Enhance retrieval results with RAG-specific processing.
        
        Args:
            retrieval_result: Results from query pipeline
            
        Returns:
            Enhanced RAG response
        """
        # Add hierarchical context
        enhanced_result = retrieval_result.copy()
        
        # Group results by hierarchy level
        hierarchy_groups = {}
        for result in enhanced_result['retrieval_results']:
            level = result['level']
            if level not in hierarchy_groups:
                hierarchy_groups[level] = []
            hierarchy_groups[level].append(result)
        
        # Add hierarchy analysis
        enhanced_result['hierarchy_analysis'] = {
            'levels_found': list(hierarchy_groups.keys()),
            'level_distribution': {level: len(results) for level, results in hierarchy_groups.items()},
            'most_relevant_level': max(hierarchy_groups.keys(), 
                                     key=lambda x: sum(r['score'] for r in hierarchy_groups[x])) 
                                     if hierarchy_groups else None
        }
        
        # Add contextual recommendations
        enhanced_result['recommendations'] = self._generate_recommendations(enhanced_result)
        
        return enhanced_result
    
    def _generate_recommendations(self, result: Dict[str, Any]) -> List[str]:
        """Generate contextual recommendations based on results."""
        recommendations = []
        
        extracted_info = result.get('extracted_information', {})
        hierarchy_analysis = result.get('hierarchy_analysis', {})
        
        # Medical procedure recommendations
        medical_info = extracted_info.get('medical', {})
        if medical_info.get('procedure'):
            recommendations.append(f"Review specific coverage details for {medical_info['procedure']}")
        
        # Geographic recommendations
        geo_info = extracted_info.get('geographic', {})
        if geo_info.get('location'):
            recommendations.append(f"Check network providers in {geo_info['location']}")
        
        # Policy recommendations
        policy_info = extracted_info.get('policy', {})
        if policy_info.get('policy_status') == 'new':
            recommendations.append("Consider waiting periods for new policies")
        
        # Hierarchy-based recommendations
        most_relevant_level = hierarchy_analysis.get('most_relevant_level')
        if most_relevant_level == 'sentence':
            recommendations.append("Specific clause details found - review exact terms")
        elif most_relevant_level == 'policy':
            recommendations.append("General policy information - may need more specific details")
        
        return recommendations
    
    def batch_process_queries(self, queries: List[str], k: int = 10) -> List[Dict[str, Any]]:
        """
        Process multiple queries through the RAG system.
        
        Args:
            queries: List of natural language queries
            k: Number of results per query
            
        Returns:
            List of RAG system responses
        """
        logger.info(f"Batch processing {len(queries)} queries through RAG system...")
        
        batch_results = []
        for i, query in enumerate(queries, 1):
            try:
                logger.info(f"Processing batch query {i}/{len(queries)}")
                result = self.process_query(query, k=k)
                batch_results.append(result)
            except Exception as e:
                logger.error(f"Error processing batch query {i}: {e}")
                batch_results.append({
                    'original_query': query,
                    'error': str(e),
                    'timestamp': time.time()
                })
        
        logger.info(f"Batch processing completed: {len(batch_results)} results")
        return batch_results
    
    def get_system_status(self) -> Dict[str, Any]:
        """Get comprehensive system status."""
        status = {
            'document_pipeline_ready': self.embedding_pipeline is not None,
            'query_pipeline_ready': self.query_pipeline is not None,
            'data_directory_exists': Path(self.data_root).exists(),
            'timestamp': time.time()
        }
        
        # Check data availability
        if status['data_directory_exists']:
            data_path = Path(self.data_root)
            status['data_statistics'] = {
                'policy_files': len(list((data_path / 'policy').glob('*.txt'))) if (data_path / 'policy').exists() else 0,
                'section_files': len(list((data_path / 'section').glob('*.txt'))) if (data_path / 'section').exists() else 0,
                'clause_files': len(list((data_path / 'clause').glob('*.txt'))) if (data_path / 'clause').exists() else 0,
                'sentence_files': len(list((data_path / 'sentence').glob('*.txt'))) if (data_path / 'sentence').exists() else 0
            }
        
        return status
    
    def close(self):
        """Close all system components."""
        try:
            if self.embedding_pipeline:
                # The embedding pipeline closes MongoDB connection automatically
                pass
            
            if self.query_pipeline:
                self.query_pipeline.close()
            
            logger.info("Complete RAG system closed successfully")
            
        except Exception as e:
            logger.error(f"Error closing RAG system: {e}")


def demonstrate_complete_system():
    """
    Demonstrate the complete RAG system with sample data.
    """
    print("Complete Hierarchical RAG System Demonstration")
    print("=" * 80)
    
    try:
        # Initialize system
        rag_system = CompleteRAGSystem()
        
        # Check system status
        status = rag_system.get_system_status()
        print(f"\nSystem Status:")
        print(f"  Data directory exists: {status['data_directory_exists']}")
        if status.get('data_statistics'):
            stats = status['data_statistics']
            total_files = sum(stats.values())
            print(f"  Total data files: {total_files}")
            for level, count in stats.items():
                print(f"    {level}: {count}")
        
        # Note: In a real implementation, you would run the document pipeline first
        # For demonstration, we'll focus on the query processing
        print(f"\n" + "="*60)
        print("DOCUMENT PROCESSING PIPELINE")
        print("="*60)
        print("Note: Document processing requires MongoDB Atlas and API keys.")
        print("Run 'python vectorbd.py' separately to process documents.")
        
        # Set up query pipeline
        print(f"\n" + "="*60)
        print("QUERY PROCESSING DEMONSTRATION")
        print("="*60)
        
        # For demonstration, we'll use the mock version
        print("Using mock components for demonstration...")
        
        # Sample queries
        test_queries = [
            "46M, knee surgery, Pune, 3-month policy",
            "32F, MRI scan, Mumbai, 1-year policy",
            "65F, cataract surgery, Bangalore, 2-year policy"
        ]
        
        print(f"\nTest Queries:")
        for i, query in enumerate(test_queries, 1):
            print(f"  {i}. {query}")
        
        # For actual implementation, uncomment this:
        # success = rag_system.setup_query_pipeline()
        # if success:
        #     for i, query in enumerate(test_queries, 1):
        #         print(f"\nProcessing Query {i}: {query}")
        #         result = rag_system.process_query(query, k=5)
        #         print(f"Results: {len(result['retrieval_results'])} documents found")
        
        print(f"\nTo run the complete system:")
        print(f"1. Set up environment variables in .env file")
        print(f"2. Run document processing: python vectorbd.py")
        print(f"3. Run query processing: python query_retrieval_pipeline.py")
        print(f"4. Use this script for integrated processing")
        
        # Close system
        rag_system.close()
        
        print(f"\n✅ System demonstration completed!")
        
    except Exception as e:
        logger.error(f"System demonstration failed: {e}")
        print(f"❌ Error: {e}")


def main():
    """
    Main function for the complete RAG system.
    """
    print("Complete Hierarchical RAG System")
    print("=" * 50)
    
    # Check if this is being run as a demonstration
    if len(os.sys.argv) > 1 and os.sys.argv[1] == "--demo":
        demonstrate_complete_system()
        return
    
    # Production usage example
    try:
        # Initialize system
        rag_system = CompleteRAGSystem()
        
        # Set up document processing (run once)
        print("Setting up document processing pipeline...")
        doc_success = rag_system.setup_document_pipeline()
        
        if doc_success:
            print("✅ Document processing completed successfully")
        else:
            print("❌ Document processing failed")
            return
        
        # Set up query processing
        print("Setting up query processing pipeline...")
        query_success = rag_system.setup_query_pipeline()
        
        if query_success:
            print("✅ Query processing pipeline ready")
        else:
            print("❌ Query processing setup failed")
            return
        
        # Example usage
        test_query = "46M, knee surgery, Pune, 3-month policy"
        print(f"\nProcessing example query: {test_query}")
        
        result = rag_system.process_query(test_query, k=5)
        
        print(f"Query processed successfully:")
        print(f"  - Extracted information: {len(result['extracted_information'])} fields")
        print(f"  - Retrieved documents: {len(result['retrieval_results'])}")
        print(f"  - Processing time: {result['pipeline_metadata']['processing_time_seconds']}s")
        print(f"  - Recommendations: {len(result['recommendations'])}")
        
        # Close system
        rag_system.close()
        
    except Exception as e:
        logger.error(f"System execution failed: {e}")
        print(f"❌ Error: {e}")


if __name__ == "__main__":
    if "--demo" in os.sys.argv:
        demonstrate_complete_system()
    else:
        main()