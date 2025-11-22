"""
Complete Query Processing & Semantic Retrieval Pipeline

This module integrates the Insurance Query Processor with the Hybrid Retrieval Engine
to provide end-to-end query processing and document retrieval for insurance claims.

Author: AI Assistant
Date: 2025
"""

import os
import json
import logging
import time
from typing import Dict, List, Any, Optional
from datetime import datetime
from pathlib import Path

from insurance_query_processor import InsuranceQueryProcessor
from hybrid_retriever import HybridRetriever, SearchResults
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class QueryRetrievalPipeline:
    """
    Complete pipeline for processing insurance queries and retrieving relevant documents.
    Combines structured query extraction with hybrid retrieval across multiple vector stores.
    """
    
    def __init__(self, storage_dir: str = "pipeline_results"):
        """
        Initialize the complete query-retrieval pipeline.
        
        Args:
            storage_dir: Directory to store pipeline results
        """
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(exist_ok=True)
        
        # Initialize components
        try:
            self.query_processor = InsuranceQueryProcessor()
            self.hybrid_retriever = HybridRetriever()
            logger.info("Query-Retrieval Pipeline initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize pipeline: {e}")
            raise
    
    def process_query(self, query: str, k: int = 20, store_results: bool = True) -> Dict[str, Any]:
        """
        Process a complete query through extraction and retrieval.
        
        Args:
            query: Natural language query
            k: Number of retrieval results to return
            store_results: Whether to store results to disk
            
        Returns:
            Complete pipeline results including extracted info and retrieved documents
        """
        start_time = time.time()
        
        try:
            logger.info(f"Processing query: {query[:100]}...")
            
            # Step 1: Extract structured information
            logger.info("Step 1: Extracting structured information...")
            extracted_info = self.query_processor.parse_query(query)
            
            # Step 2: Perform hybrid retrieval
            logger.info("Step 2: Performing hybrid retrieval...")
            retrieval_results = self.hybrid_retriever.retrieve(extracted_info, k=k)
            
            # Step 3: Compile complete results
            end_time = time.time()
            processing_time = end_time - start_time
            
            pipeline_results = {
                'original_query': query,
                'extracted_information': extracted_info,
                'retrieval_results': [
                    {
                        'chunk_id': result.chunk_id,
                        'text': result.text,
                        'score': result.score,
                        'model': result.model,
                        'level': result.level,
                        'parent_id': result.parent_id,
                        'metadata': result.metadata,
                        'retrieval_method': result.retrieval_method
                    }
                    for result in retrieval_results
                ],
                'pipeline_metadata': {
                    'processing_time_seconds': round(processing_time, 3),
                    'total_results': len(retrieval_results),
                    'timestamp': datetime.now().isoformat(),
                    'semantic_query': extracted_info.get('semantic_query', ''),
                    'keyword_query': extracted_info.get('keyword_query', '')
                }
            }
            
            # Store results if requested
            if store_results:
                self._store_pipeline_results(pipeline_results)
            
            logger.info(f"Pipeline completed in {processing_time:.3f}s with {len(retrieval_results)} results")
            return pipeline_results
            
        except Exception as e:
            logger.error(f"Error in pipeline processing: {e}")
            raise
    
    def batch_process_queries(self, queries: List[str], k: int = 20) -> List[Dict[str, Any]]:
        """
        Process multiple queries in batch.
        
        Args:
            queries: List of natural language queries
            k: Number of results per query
            
        Returns:
            List of pipeline results for each query
        """
        logger.info(f"Processing {len(queries)} queries in batch...")
        
        batch_results = []
        for i, query in enumerate(queries, 1):
            try:
                logger.info(f"Processing query {i}/{len(queries)}")
                result = self.process_query(query, k=k, store_results=False)
                batch_results.append(result)
            except Exception as e:
                logger.error(f"Error processing query {i}: {e}")
                # Add error result
                batch_results.append({
                    'original_query': query,
                    'error': str(e),
                    'timestamp': datetime.now().isoformat()
                })
        
        # Store batch results
        self._store_batch_results(batch_results)
        
        logger.info(f"Batch processing completed: {len(batch_results)} results")
        return batch_results
    
    def analyze_query_patterns(self, limit: int = 50) -> Dict[str, Any]:
        """
        Analyze patterns in processed queries for insights.
        
        Args:
            limit: Maximum number of queries to analyze
            
        Returns:
            Analysis results
        """
        try:
            # Load extracted queries
            extracted_queries = self.query_processor.load_extracted_queries()
            
            if not extracted_queries:
                logger.warning("No extracted queries found for analysis")
                return {}
            
            # Analyze patterns
            analysis = {
                'total_queries': len(extracted_queries),
                'demographic_patterns': self._analyze_demographics(extracted_queries[:limit]),
                'medical_patterns': self._analyze_medical_info(extracted_queries[:limit]),
                'geographic_patterns': self._analyze_geography(extracted_queries[:limit]),
                'policy_patterns': self._analyze_policy_info(extracted_queries[:limit]),
                'query_complexity': self._analyze_query_complexity(extracted_queries[:limit])
            }
            
            # Store analysis
            self._store_analysis_results(analysis)
            
            return analysis
            
        except Exception as e:
            logger.error(f"Error in query pattern analysis: {e}")
            return {}
    
    def _analyze_demographics(self, queries: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze demographic patterns in queries."""
        ages = []
        genders = []
        
        for query in queries:
            demo = query.get('demographic', {})
            if demo.get('age'):
                ages.append(demo['age'])
            if demo.get('gender'):
                genders.append(demo['gender'])
        
        return {
            'age_distribution': {
                'count': len(ages),
                'average': sum(ages) / len(ages) if ages else 0,
                'min': min(ages) if ages else None,
                'max': max(ages) if ages else None
            },
            'gender_distribution': {
                'male': genders.count('male'),
                'female': genders.count('female'),
                'other': len([g for g in genders if g not in ['male', 'female']])
            }
        }
    
    def _analyze_medical_info(self, queries: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze medical information patterns."""
        procedures = []
        procedure_types = []
        
        for query in queries:
            medical = query.get('medical', {})
            if medical.get('procedure'):
                procedures.append(medical['procedure'])
            if medical.get('procedure_type'):
                procedure_types.append(medical['procedure_type'])
        
        # Count occurrences
        procedure_counts = {}
        for proc in procedures:
            procedure_counts[proc] = procedure_counts.get(proc, 0) + 1
        
        type_counts = {}
        for proc_type in procedure_types:
            type_counts[proc_type] = type_counts.get(proc_type, 0) + 1
        
        return {
            'total_procedures': len(procedures),
            'unique_procedures': len(set(procedures)),
            'most_common_procedures': sorted(procedure_counts.items(), key=lambda x: x[1], reverse=True)[:5],
            'procedure_type_distribution': type_counts
        }
    
    def _analyze_geography(self, queries: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze geographic patterns."""
        locations = []
        region_codes = []
        
        for query in queries:
            geo = query.get('geographic', {})
            if geo.get('location'):
                locations.append(geo['location'])
            if geo.get('region_code'):
                region_codes.append(geo['region_code'])
        
        location_counts = {}
        for loc in locations:
            location_counts[loc] = location_counts.get(loc, 0) + 1
        
        return {
            'total_locations': len(locations),
            'unique_locations': len(set(locations)),
            'most_common_locations': sorted(location_counts.items(), key=lambda x: x[1], reverse=True)[:5],
            'region_distribution': {code: region_codes.count(code) for code in set(region_codes)}
        }
    
    def _analyze_policy_info(self, queries: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze policy information patterns."""
        durations = []
        statuses = []
        
        for query in queries:
            policy = query.get('policy', {})
            if policy.get('duration'):
                durations.append(policy['duration'])
            if policy.get('policy_status'):
                statuses.append(policy['policy_status'])
        
        status_counts = {}
        for status in statuses:
            status_counts[status] = status_counts.get(status, 0) + 1
        
        return {
            'total_policies': len(durations),
            'policy_status_distribution': status_counts,
            'common_durations': list(set(durations))
        }
    
    def _analyze_query_complexity(self, queries: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze query complexity patterns."""
        semantic_lengths = []
        keyword_lengths = []
        
        for query in queries:
            semantic = query.get('semantic_query', '')
            keywords = query.get('keyword_query', '')
            
            semantic_lengths.append(len(semantic.split()) if semantic else 0)
            keyword_lengths.append(len(keywords.split()) if keywords else 0)
        
        return {
            'semantic_query_stats': {
                'average_length': sum(semantic_lengths) / len(semantic_lengths) if semantic_lengths else 0,
                'max_length': max(semantic_lengths) if semantic_lengths else 0
            },
            'keyword_query_stats': {
                'average_length': sum(keyword_lengths) / len(keyword_lengths) if keyword_lengths else 0,
                'max_length': max(keyword_lengths) if keyword_lengths else 0
            }
        }
    
    def _store_pipeline_results(self, results: Dict[str, Any]) -> None:
        """Store pipeline results to JSON file."""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"pipeline_results_{timestamp}.json"
            filepath = self.storage_dir / filename
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Pipeline results stored to: {filepath}")
            
        except Exception as e:
            logger.error(f"Error storing pipeline results: {e}")
    
    def _store_batch_results(self, batch_results: List[Dict[str, Any]]) -> None:
        """Store batch processing results."""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"batch_results_{timestamp}.json"
            filepath = self.storage_dir / filename
            
            batch_data = {
                'batch_timestamp': datetime.now().isoformat(),
                'total_queries': len(batch_results),
                'successful_queries': len([r for r in batch_results if 'error' not in r]),
                'failed_queries': len([r for r in batch_results if 'error' in r]),
                'results': batch_results
            }
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(batch_data, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Batch results stored to: {filepath}")
            
        except Exception as e:
            logger.error(f"Error storing batch results: {e}")
    
    def _store_analysis_results(self, analysis: Dict[str, Any]) -> None:
        """Store analysis results."""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"query_analysis_{timestamp}.json"
            filepath = self.storage_dir / filename
            
            analysis_data = {
                'analysis_timestamp': datetime.now().isoformat(),
                'analysis': analysis
            }
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(analysis_data, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Analysis results stored to: {filepath}")
            
        except Exception as e:
            logger.error(f"Error storing analysis results: {e}")
    
    def close(self):
        """Close all connections and cleanup."""
        try:
            self.hybrid_retriever.close()
            logger.info("Pipeline closed successfully")
        except Exception as e:
            logger.error(f"Error closing pipeline: {e}")


def main():
    """
    Example usage of the complete Query-Retrieval Pipeline.
    """
    print("Complete Query Processing & Semantic Retrieval Pipeline")
    print("=" * 80)
    
    try:
        # Initialize pipeline
        pipeline = QueryRetrievalPipeline()
        
        # Test queries
        test_queries = [
            "46M, knee surgery, Pune, 3-month policy",
            "32 year old female, MRI scan in Mumbai, 1 year old insurance policy",
            "Emergency appendectomy for 28 year old man in Delhi, 6 month policy",
            "Cataract surgery, 65 year old woman, Bangalore, 2 year old policy",
            "Heart surgery consultation for 55M in Chennai, new policy"
        ]
        
        print(f"Processing {len(test_queries)} test queries...")
        print("-" * 80)
        
        # Process individual query (detailed example)
        test_query = test_queries[0]
        print(f"\nDetailed Processing Example:")
        print(f"Query: {test_query}")
        print("-" * 40)
        
        result = pipeline.process_query(test_query, k=5)
        
        print("\nExtracted Information:")
        print(json.dumps(result['extracted_information'], indent=2))
        
        print(f"\nRetrieval Results: {len(result['retrieval_results'])} found")
        for i, res in enumerate(result['retrieval_results'][:3], 1):
            print(f"\nResult {i}:")
            print(f"  Chunk ID: {res['chunk_id']}")
            print(f"  Level: {res['level']}")
            print(f"  Score: {res['score']:.4f}")
            print(f"  Method: {res['retrieval_method']}")
            print(f"  Text: {res['text'][:150]}...")
        
        print(f"\nProcessing Time: {result['pipeline_metadata']['processing_time_seconds']}s")
        
        # Batch processing example
        print(f"\n\nBatch Processing Example:")
        print("-" * 40)
        
        batch_results = pipeline.batch_process_queries(test_queries[:3], k=3)
        
        print(f"Batch processed {len(batch_results)} queries")
        for i, batch_result in enumerate(batch_results, 1):
            if 'error' not in batch_result:
                total_results = len(batch_result['retrieval_results'])
                processing_time = batch_result['pipeline_metadata']['processing_time_seconds']
                print(f"  Query {i}: {total_results} results in {processing_time}s")
            else:
                print(f"  Query {i}: ERROR - {batch_result['error']}")
        
        # Analysis example
        print(f"\n\nQuery Pattern Analysis:")
        print("-" * 40)
        
        analysis = pipeline.analyze_query_patterns()
        
        if analysis:
            print(f"Total queries analyzed: {analysis.get('total_queries', 0)}")
            
            # Demographics
            demo = analysis.get('demographic_patterns', {})
            age_dist = demo.get('age_distribution', {})
            if age_dist.get('count', 0) > 0:
                print(f"Average age: {age_dist.get('average', 0):.1f} years")
            
            # Medical
            medical = analysis.get('medical_patterns', {})
            if medical.get('most_common_procedures'):
                top_proc = medical['most_common_procedures'][0]
                print(f"Most common procedure: {top_proc[0]} ({top_proc[1]} times)")
            
            # Geographic
            geo = analysis.get('geographic_patterns', {})
            if geo.get('most_common_locations'):
                top_loc = geo['most_common_locations'][0]
                print(f"Most common location: {top_loc[0]} ({top_loc[1]} times)")
        
        # Close pipeline
        pipeline.close()
        
        print(f"\n\n✅ Pipeline demonstration completed successfully!")
        print(f"Check the following directories for stored results:")
        print(f"  - query_extractions/: Extracted query information")
        print(f"  - retrieval_results/: Retrieval results")
        print(f"  - pipeline_results/: Complete pipeline results")
        
    except Exception as e:
        logger.error(f"Pipeline demonstration failed: {e}")
        print(f"❌ Error: {e}")


if __name__ == "__main__":
    main()