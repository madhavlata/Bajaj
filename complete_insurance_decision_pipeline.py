"""
Complete Insurance Decision Pipeline

This module integrates the entire insurance processing pipeline:
1. Query Processing & Semantic Retrieval
2. Multi-LLM Reasoning & Decision Making

Provides end-to-end processing from natural language queries to final
auditable insurance decisions with detailed reasoning chains.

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

# Import existing pipeline components
from query_retrieval_pipeline import QueryRetrievalPipeline
from reasoning_llm_pipeline import (
    ReasoningLLMPipeline, 
    PolicyReasoningChain, 
    generate_final_decision_json,
    DecisionType
)

from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CompleteInsuranceDecisionPipeline:
    """
    Complete end-to-end insurance decision pipeline integrating:
    - Query processing and semantic retrieval
    - Multi-LLM reasoning and decision making
    - Structured JSON output with audit trail
    """
    
    def __init__(self, storage_dir: str = "complete_pipeline_results"):
        """
        Initialize the complete insurance decision pipeline.
        
        Args:
            storage_dir: Directory to store complete pipeline results
        """
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(exist_ok=True)
        
        # Initialize pipeline components
        try:
            self.query_pipeline = QueryRetrievalPipeline()
            self.reasoning_pipeline = ReasoningLLMPipeline()
            self.reasoning_chain = PolicyReasoningChain(self.reasoning_pipeline)
            
            logger.info("Complete Insurance Decision Pipeline initialized")
            
        except Exception as e:
            logger.error(f"Failed to initialize pipeline: {e}")
            raise
    
    def process_insurance_claim(self, query: str, k: int = 10) -> Dict[str, Any]:
        """
        Process complete insurance claim from query to final decision.
        
        Args:
            query: Natural language insurance query
            k: Number of policy contexts to retrieve
            
        Returns:
            Complete decision result with reasoning chain
        """
        start_time = time.time()
        
        try:
            logger.info(f"Processing insurance claim: {query[:50]}...")
            
            # Stage 1: Query Processing and Retrieval
            logger.info("Stage 1: Query processing and semantic retrieval")
            retrieval_result = self.query_pipeline.process_query(query, k=k, store_results=False)
            
            extracted_info = retrieval_result['extracted_information']
            retrieved_contexts = retrieval_result['retrieval_results']
            
            logger.info(f"Retrieved {len(retrieved_contexts)} relevant contexts")
            
            # Stage 2: Multi-LLM Reasoning and Decision
            logger.info("Stage 2: Multi-LLM reasoning and decision making")
            decision_result = generate_final_decision_json(
                query, retrieved_contexts, extracted_info
            )
            
            # Stage 3: Combine and Enhance Results
            logger.info("Stage 3: Combining results and generating final output")
            complete_result = self._combine_pipeline_results(
                query, retrieval_result, decision_result, start_time
            )
            
            # Store complete result
            self._store_complete_result(complete_result)
            
            processing_time = time.time() - start_time
            logger.info(f"Complete pipeline processing finished in {processing_time:.3f}s")
            
            return complete_result
            
        except Exception as e:
            logger.error(f"Error in complete pipeline processing: {e}")
            return self._create_error_result(query, str(e), start_time)
    
    def batch_process_claims(self, queries: List[str], k: int = 10) -> List[Dict[str, Any]]:
        """
        Process multiple insurance claims in batch.
        
        Args:
            queries: List of natural language queries
            k: Number of contexts per query
            
        Returns:
            List of complete decision results
        """
        logger.info(f"Batch processing {len(queries)} insurance claims")
        
        batch_results = []
        for i, query in enumerate(queries, 1):
            try:
                logger.info(f"Processing claim {i}/{len(queries)}")
                result = self.process_insurance_claim(query, k=k)
                batch_results.append(result)
                
                # Brief pause between requests to avoid rate limits
                time.sleep(0.5)
                
            except Exception as e:
                logger.error(f"Error processing claim {i}: {e}")
                batch_results.append(self._create_error_result(query, str(e)))
        
        # Store batch results
        self._store_batch_results(batch_results)
        
        logger.info(f"Batch processing completed: {len(batch_results)} results")
        return batch_results
    
    def analyze_decision_patterns(self, limit: int = 50) -> Dict[str, Any]:
        """
        Analyze patterns in processed decisions for insights.
        
        Args:
            limit: Maximum number of decisions to analyze
            
        Returns:
            Analysis results with decision patterns and insights
        """
        try:
            # Load recent decision results
            decision_files = list(self.storage_dir.glob("complete_result_*.json"))
            decision_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
            
            decisions = []
            for filepath in decision_files[:limit]:
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        decisions.append(data)
                except Exception as e:
                    logger.warning(f"Error loading {filepath}: {e}")
                    continue
            
            if not decisions:
                logger.warning("No decision data found for analysis")
                return {}
            
            # Analyze decision patterns
            analysis = {
                'total_decisions': len(decisions),
                'decision_distribution': self._analyze_decision_distribution(decisions),
                'confidence_analysis': self._analyze_confidence_patterns(decisions),
                'processing_performance': self._analyze_processing_performance(decisions),
                'reasoning_patterns': self._analyze_reasoning_patterns(decisions),
                'amount_patterns': self._analyze_amount_patterns(decisions),
                'common_procedures': self._analyze_procedure_patterns(decisions)
            }
            
            # Store analysis results
            self._store_analysis_results(analysis)
            
            return analysis
            
        except Exception as e:
            logger.error(f"Error in decision pattern analysis: {e}")
            return {'error': str(e)}
    
    def _combine_pipeline_results(self, query: str, retrieval_result: Dict[str, Any], 
                                decision_result: Dict[str, Any], start_time: float) -> Dict[str, Any]:
        """Combine retrieval and decision results into comprehensive output."""
        
        processing_time = time.time() - start_time
        
        # Extract key metrics
        retrieval_metrics = retrieval_result.get('pipeline_metadata', {})
        decision_metrics = decision_result.get('metadata', {})
        
        complete_result = {
            # Core decision information
            'final_decision': decision_result.get('decision', 'PENDING'),
            'confidence_score': decision_result.get('confidence_score', 0.0),
            'calculated_amount': self._extract_amount(decision_result),
            
            # Original query and extraction
            'original_query': query,
            'extracted_information': retrieval_result.get('extracted_information', {}),
            
            # Reasoning and justification
            'llm_justification': decision_result.get('justification', ''),
            'reasoning_chain': decision_result.get('reasoning_chain', []),
            'supporting_clauses': decision_result.get('supporting_clauses', []),
            
            # Retrieved contexts
            'retrieved_contexts': retrieval_result.get('retrieval_results', []),
            'context_summary': self._summarize_contexts(retrieval_result.get('retrieval_results', [])),
            
            # Validation and quality metrics
            'validation_result': decision_result.get('validation', {}),
            'decision_quality_score': self._calculate_decision_quality(decision_result),
            
            # Processing metadata
            'processing_stages': {
                'query_processing': {
                    'time_seconds': retrieval_metrics.get('processing_time_seconds', 0),
                    'contexts_retrieved': len(retrieval_result.get('retrieval_results', [])),
                    'semantic_query': retrieval_result.get('extracted_information', {}).get('semantic_query', ''),
                    'keyword_query': retrieval_result.get('extracted_information', {}).get('keyword_query', '')
                },
                'decision_reasoning': {
                    'time_seconds': decision_metrics.get('processing_time_seconds', 0),
                    'reasoning_steps': len(decision_result.get('reasoning_chain', [])),
                    'llm_models_used': decision_metrics.get('llm_models_used', [])
                }
            },
            
            # Complete pipeline metadata
            'pipeline_metadata': {
                'total_processing_time': round(processing_time, 3),
                'timestamp': datetime.now().isoformat(),
                'pipeline_version': '1.0',
                'stages_completed': ['query_processing', 'semantic_retrieval', 'llm_reasoning', 'decision_consolidation'],
                'success': True
            }
        }
        
        return complete_result
    
    def _extract_amount(self, decision_result: Dict[str, Any]) -> Optional[str]:
        """Extract calculated amount from decision result."""
        amount_calc = decision_result.get('amount_calculation')
        if amount_calc:
            return amount_calc.get('calculated_amount')
        
        # Try to extract from reasoning chain
        for step in decision_result.get('reasoning_chain', []):
            if step.get('step') == 'Amount Calculation':
                conclusion = step.get('conclusion', '')
                if '₹' in conclusion:
                    import re
                    amounts = re.findall(r'₹[\d,]+', conclusion)
                    if amounts:
                        return amounts[0]
        
        return None
    
    def _summarize_contexts(self, contexts: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Create summary of retrieved contexts."""
        if not contexts:
            return {}
        
        # Group by level
        level_distribution = {}
        model_distribution = {}
        
        for context in contexts:
            level = context.get('level', 'unknown')
            model = context.get('model', 'unknown')
            
            level_distribution[level] = level_distribution.get(level, 0) + 1
            model_distribution[model] = model_distribution.get(model, 0) + 1
        
        return {
            'total_contexts': len(contexts),
            'level_distribution': level_distribution,
            'model_distribution': model_distribution,
            'average_score': sum(c.get('score', 0) for c in contexts) / len(contexts),
            'top_score': max(c.get('score', 0) for c in contexts),
            'retrieval_methods': list(set(c.get('retrieval_method', '') for c in contexts))
        }
    
    def _calculate_decision_quality(self, decision_result: Dict[str, Any]) -> float:
        """Calculate overall decision quality score."""
        quality_factors = []
        
        # Confidence score
        confidence = decision_result.get('confidence_score', 0.0)
        quality_factors.append(confidence * 0.3)
        
        # Reasoning chain completeness
        reasoning_chain = decision_result.get('reasoning_chain', [])
        expected_steps = 4  # Coverage, Eligibility, Amount, Decision
        completeness = min(len(reasoning_chain) / expected_steps, 1.0)
        quality_factors.append(completeness * 0.25)
        
        # Validation result
        validation = decision_result.get('validation', {})
        validation_score = 1.0 if validation.get('is_valid', True) else 0.5
        quality_factors.append(validation_score * 0.2)
        
        # Supporting evidence strength
        total_evidence = sum(len(step.get('evidence', [])) for step in reasoning_chain)
        evidence_score = min(total_evidence / 10, 1.0)  # Normalize to 1.0
        quality_factors.append(evidence_score * 0.25)
        
        return sum(quality_factors)
    
    def _analyze_decision_distribution(self, decisions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze distribution of decision types."""
        decision_counts = {}
        for decision in decisions:
            decision_type = decision.get('final_decision', 'UNKNOWN')
            decision_counts[decision_type] = decision_counts.get(decision_type, 0) + 1
        
        total = len(decisions)
        return {
            'counts': decision_counts,
            'percentages': {k: round(v/total*100, 1) for k, v in decision_counts.items()},
            'most_common': max(decision_counts, key=decision_counts.get) if decision_counts else None
        }
    
    def _analyze_confidence_patterns(self, decisions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze confidence score patterns."""
        confidences = [d.get('confidence_score', 0.0) for d in decisions]
        
        if not confidences:
            return {}
        
        return {
            'average_confidence': round(sum(confidences) / len(confidences), 3),
            'min_confidence': min(confidences),
            'max_confidence': max(confidences),
            'high_confidence_count': len([c for c in confidences if c > 0.8]),
            'low_confidence_count': len([c for c in confidences if c < 0.5])
        }
    
    def _analyze_processing_performance(self, decisions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze processing performance metrics."""
        processing_times = []
        for decision in decisions:
            total_time = decision.get('pipeline_metadata', {}).get('total_processing_time', 0)
            if total_time > 0:
                processing_times.append(total_time)
        
        if not processing_times:
            return {}
        
        return {
            'average_time_seconds': round(sum(processing_times) / len(processing_times), 3),
            'min_time_seconds': min(processing_times),
            'max_time_seconds': max(processing_times),
            'total_decisions_analyzed': len(processing_times)
        }
    
    def _analyze_reasoning_patterns(self, decisions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze reasoning chain patterns."""
        step_counts = []
        step_types = {}
        
        for decision in decisions:
            reasoning_chain = decision.get('reasoning_chain', [])
            step_counts.append(len(reasoning_chain))
            
            for step in reasoning_chain:
                step_name = step.get('step', 'Unknown')
                step_types[step_name] = step_types.get(step_name, 0) + 1
        
        return {
            'average_steps': round(sum(step_counts) / len(step_counts), 1) if step_counts else 0,
            'step_type_distribution': step_types,
            'complete_chains': len([c for c in step_counts if c >= 4])  # All 4 expected steps
        }
    
    def _analyze_amount_patterns(self, decisions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze calculated amount patterns."""
        amounts = []
        
        for decision in decisions:
            amount_str = decision.get('calculated_amount')
            if amount_str:
                # Extract numeric value
                import re
                numeric_match = re.search(r'[\d,]+', amount_str.replace(',', ''))
                if numeric_match:
                    try:
                        amount = int(numeric_match.group().replace(',', ''))
                        amounts.append(amount)
                    except ValueError:
                        continue
        
        if not amounts:
            return {}
        
        return {
            'average_amount': round(sum(amounts) / len(amounts), 2),
            'min_amount': min(amounts),
            'max_amount': max(amounts),
            'total_approved_amount': sum(amounts),
            'decisions_with_amounts': len(amounts)
        }
    
    def _analyze_procedure_patterns(self, decisions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze common procedure patterns."""
        procedures = []
        
        for decision in decisions:
            extracted_info = decision.get('extracted_information', {})
            medical_info = extracted_info.get('medical', {})
            procedure = medical_info.get('procedure')
            
            if procedure:
                procedures.append(procedure.lower())
        
        procedure_counts = {}
        for proc in procedures:
            procedure_counts[proc] = procedure_counts.get(proc, 0) + 1
        
        return {
            'total_procedures': len(procedures),
            'unique_procedures': len(set(procedures)),
            'most_common_procedures': sorted(procedure_counts.items(), key=lambda x: x[1], reverse=True)[:5]
        }
    
    def _create_error_result(self, query: str, error: str, start_time: float = None) -> Dict[str, Any]:
        """Create error result structure."""
        processing_time = time.time() - start_time if start_time else 0
        
        return {
            'final_decision': 'ERROR',
            'confidence_score': 0.0,
            'original_query': query,
            'error': error,
            'pipeline_metadata': {
                'total_processing_time': processing_time,
                'timestamp': datetime.now().isoformat(),
                'success': False,
                'error_stage': 'pipeline_processing'
            }
        }
    
    def _store_complete_result(self, result: Dict[str, Any]) -> None:
        """Store complete pipeline result."""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"complete_result_{timestamp}.json"
            filepath = self.storage_dir / filename
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Complete result stored to: {filepath}")
            
        except Exception as e:
            logger.error(f"Error storing complete result: {e}")
    
    def _store_batch_results(self, batch_results: List[Dict[str, Any]]) -> None:
        """Store batch processing results."""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"batch_complete_results_{timestamp}.json"
            filepath = self.storage_dir / filename
            
            batch_data = {
                'batch_timestamp': datetime.now().isoformat(),
                'total_claims': len(batch_results),
                'successful_claims': len([r for r in batch_results if r.get('pipeline_metadata', {}).get('success', False)]),
                'failed_claims': len([r for r in batch_results if not r.get('pipeline_metadata', {}).get('success', True)]),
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
            filename = f"decision_analysis_{timestamp}.json"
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
        """Close all pipeline components."""
        try:
            if hasattr(self, 'query_pipeline'):
                self.query_pipeline.close()
            
            logger.info("Complete Insurance Decision Pipeline closed")
            
        except Exception as e:
            logger.error(f"Error closing pipeline: {e}")


def main():
    """
    Example usage of the Complete Insurance Decision Pipeline.
    """
    print("Complete Insurance Decision Pipeline - Example Usage")
    print("=" * 80)
    
    try:
        # Initialize pipeline
        pipeline = CompleteInsuranceDecisionPipeline()
        
        # Test queries
        test_queries = [
            "46M, knee surgery, Pune, 3-month policy",
            "32F, MRI scan, Mumbai, 1-year policy",
            "65F, cataract surgery, Bangalore, 2-year policy"
        ]
        
        print(f"Processing {len(test_queries)} test claims...")
        print("-" * 80)
        
        # Process individual claim (detailed example)
        test_query = test_queries[0]
        print(f"\nDetailed Processing Example:")
        print(f"Claim: {test_query}")
        print("-" * 40)
        
        result = pipeline.process_insurance_claim(test_query, k=5)
        
        print(f"\nFINAL DECISION: {result['final_decision']}")
        print(f"Confidence Score: {result['confidence_score']:.3f}")
        
        if result.get('calculated_amount'):
            print(f"Calculated Amount: {result['calculated_amount']}")
        
        print(f"\nReasoning Chain ({len(result['reasoning_chain'])} steps):")
        for i, step in enumerate(result['reasoning_chain'], 1):
            print(f"  {i}. {step['step']}: {step['conclusion']}")
        
        print(f"\nProcessing Time: {result['pipeline_metadata']['total_processing_time']}s")
        print(f"Contexts Retrieved: {result['context_summary']['total_contexts']}")
        
        # Batch processing example
        print(f"\n\nBatch Processing Example:")
        print("-" * 40)
        
        batch_results = pipeline.batch_process_claims(test_queries[:2], k=3)
        
        print(f"Batch processed {len(batch_results)} claims:")
        for i, batch_result in enumerate(batch_results, 1):
            if batch_result.get('pipeline_metadata', {}).get('success', False):
                decision = batch_result['final_decision']
                confidence = batch_result['confidence_score']
                processing_time = batch_result['pipeline_metadata']['total_processing_time']
                print(f"  Claim {i}: {decision} (confidence: {confidence:.3f}, time: {processing_time}s)")
            else:
                print(f"  Claim {i}: ERROR - {batch_result.get('error', 'Unknown error')}")
        
        # Analysis example
        print(f"\n\nDecision Pattern Analysis:")
        print("-" * 40)
        
        analysis = pipeline.analyze_decision_patterns()
        
        if analysis and 'total_decisions' in analysis:
            print(f"Total decisions analyzed: {analysis['total_decisions']}")
            
            # Decision distribution
            decision_dist = analysis.get('decision_distribution', {})
            if decision_dist.get('counts'):
                print(f"Decision distribution:")
                for decision_type, count in decision_dist['counts'].items():
                    percentage = decision_dist['percentages'].get(decision_type, 0)
                    print(f"  {decision_type}: {count} ({percentage}%)")
            
            # Performance metrics
            performance = analysis.get('processing_performance', {})
            if performance.get('average_time_seconds'):
                print(f"Average processing time: {performance['average_time_seconds']}s")
            
            # Confidence analysis
            confidence_analysis = analysis.get('confidence_analysis', {})
            if confidence_analysis.get('average_confidence'):
                print(f"Average confidence score: {confidence_analysis['average_confidence']}")
        
        # Close pipeline
        pipeline.close()
        
        print(f"\n\n✅ Complete pipeline demonstration finished!")
        print(f"Check the following directories for detailed results:")
        print(f"  - complete_pipeline_results/: Complete decision results")
        print(f"  - decision_results/: Individual reasoning outputs")
        print(f"  - query_extractions/: Query extraction results")
        print(f"  - retrieval_results/: Document retrieval results")
        
    except Exception as e:
        logger.error(f"Pipeline demonstration failed: {e}")
        print(f"❌ Error: {e}")


if __name__ == "__main__":
    main()