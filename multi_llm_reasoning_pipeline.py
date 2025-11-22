"""
Multi-LLM Insurance Reasoning Pipeline with DeepSeek and Gemini

This module implements a sophisticated multi-LLM reasoning pipeline that orchestrates
inference across DeepSeek (reasoning), Gemini (extraction/validation) with OpenAI fallback
to make auditable insurance decisions using Chain-of-Thought reasoning.

Author: AI Assistant  
Date: 2025
"""

import os
import json
import logging
import time
from typing import Dict, List, Any, Optional, Union, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from enum import Enum

import openai
import google.generativeai as genai
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DecisionType(Enum):
    """Enumeration for insurance decision types."""
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    PARTIAL = "PARTIAL"
    PENDING = "PENDING"


@dataclass
class ReasoningStep:
    """Data class for individual reasoning steps."""
    step_name: str
    analysis: str
    conclusion: str
    confidence: float
    supporting_evidence: List[str]
    timestamp: str


@dataclass
class DecisionResult:
    """Data class for final decision result."""
    decision: DecisionType
    justification: str
    reasoning_chain: List[ReasoningStep]
    supporting_clauses: List[str]
    confidence_score: float
    amount_calculation: Optional[Dict[str, Any]]
    processing_time: float
    timestamp: str


class MultiLLMReasoningPipeline:
    """
    Multi-LLM orchestration pipeline using DeepSeek, Gemini, and OpenAI fallback.
    
    - DeepSeek for primary reasoning (with OpenAI fallback)
    - Gemini for extraction and validation (with OpenAI fallback)
    """
    
    def __init__(self, storage_dir: str = "decision_results"):
        """
        Initialize the Multi-LLM Reasoning Pipeline.
        
        Args:
            storage_dir: Directory to store decision results
        """
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(exist_ok=True)
        
        # Initialize LLM clients with fallback logic
        self.reasoning_llm = self._init_reasoning_llm()
        self.extraction_llm = self._init_extraction_llm()
        self.validation_llm = self._init_validation_llm()
        
        # Track which models are actually being used
        self.active_models = {
            "reasoning": "unknown",
            "extraction": "unknown", 
            "validation": "unknown"
        }
        
        logger.info("Multi-LLM Reasoning Pipeline initialized")
    
    def _init_reasoning_llm(self):
        """Initialize reasoning LLM: DeepSeek first, then OpenAI fallback."""
        # Try DeepSeek first
        deepseek_key = os.getenv('DEEPSEEK_API_KEY')
        if deepseek_key:
            try:
                import httpx
                http_client = httpx.Client(timeout=60.0)
                client = openai.OpenAI(
                    api_key=deepseek_key,
                    base_url="https://api.deepseek.com",
                    http_client=http_client
                )
                # Test the connection
                test_response = client.chat.completions.create(
                    model="deepseek-reasoner",
                    messages=[{"role": "user", "content": "test"}],
                    max_tokens=1
                )
                self.active_models["reasoning"] = "deepseek-reasoner"
                logger.info("Reasoning LLM: DeepSeek-R1 initialized successfully")
                return {"client": client, "type": "deepseek", "model": "deepseek-reasoner"}
            except Exception as e:
                logger.warning(f"DeepSeek failed ({e}), falling back to OpenAI")
        
        # Fallback to OpenAI
        openai_key = os.getenv('OPENAI_API_KEY')
        if openai_key:
            try:
                import httpx
                http_client = httpx.Client(timeout=30.0)
                client = openai.OpenAI(api_key=openai_key, http_client=http_client)
                self.active_models["reasoning"] = "gpt-4"
                logger.info("Reasoning LLM: OpenAI GPT-4 (fallback) initialized")
                return {"client": client, "type": "openai", "model": "gpt-4"}
            except Exception as e:
                logger.error(f"OpenAI fallback also failed: {e}")
        
        logger.error("No working reasoning LLM found")
        return None
    
    def _init_extraction_llm(self):
        """Initialize extraction LLM: Gemini first, then OpenAI fallback."""
        # Try Gemini first
        gemini_key = os.getenv('GEMINI_API_KEY')
        if gemini_key:
            try:
                genai.configure(api_key=gemini_key)
                client = genai.GenerativeModel('gemini-1.5-pro')
                # Test the connection
                test_response = client.generate_content(
                    "test",
                    generation_config=genai.types.GenerationConfig(max_output_tokens=1)
                )
                self.active_models["extraction"] = "gemini-1.5-pro"
                logger.info("Extraction LLM: Gemini-1.5-Pro initialized successfully")
                return {"client": client, "type": "gemini", "model": "gemini-1.5-pro"}
            except Exception as e:
                logger.warning(f"Gemini failed ({e}), falling back to OpenAI")
        
        # Fallback to OpenAI
        openai_key = os.getenv('OPENAI_API_KEY')
        if openai_key:
            try:
                import httpx
                http_client = httpx.Client(timeout=30.0)
                client = openai.OpenAI(api_key=openai_key, http_client=http_client)
                self.active_models["extraction"] = "gpt-3.5-turbo"
                logger.info("Extraction LLM: OpenAI GPT-3.5-Turbo (fallback) initialized")
                return {"client": client, "type": "openai", "model": "gpt-3.5-turbo"}
            except Exception as e:
                logger.error(f"OpenAI fallback also failed: {e}")
        
        logger.error("No working extraction LLM found")
        return None
    
    def _init_validation_llm(self):
        """Initialize validation LLM: Gemini first, then OpenAI fallback."""
        # Try Gemini first
        gemini_key = os.getenv('GEMINI_API_KEY')
        if gemini_key:
            try:
                genai.configure(api_key=gemini_key)
                client = genai.GenerativeModel('gemini-1.5-pro')
                # Test the connection
                test_response = client.generate_content(
                    "test",
                    generation_config=genai.types.GenerationConfig(max_output_tokens=1)
                )
                self.active_models["validation"] = "gemini-1.5-pro"
                logger.info("Validation LLM: Gemini-1.5-Pro initialized successfully")
                return {"client": client, "type": "gemini", "model": "gemini-1.5-pro"}
            except Exception as e:
                logger.warning(f"Gemini failed ({e}), falling back to OpenAI")
        
        # Fallback to OpenAI
        openai_key = os.getenv('OPENAI_API_KEY')
        if openai_key:
            try:
                import httpx
                http_client = httpx.Client(timeout=30.0)
                client = openai.OpenAI(api_key=openai_key, http_client=http_client)
                self.active_models["validation"] = "gpt-4"
                logger.info("Validation LLM: OpenAI GPT-4 (fallback) initialized")
                return {"client": client, "type": "openai", "model": "gpt-4"}
            except Exception as e:
                logger.error(f"OpenAI fallback also failed: {e}")
        
        logger.error("No working validation LLM found")
        return None
    
    def process_with_reasoning(self, query: str, retrieved_contexts: List[Dict[str, Any]]) -> str:
        """
        Process query with retrieved contexts using the reasoning LLM.
        
        Args:
            query: Original user query
            retrieved_contexts: List of retrieved policy contexts
            
        Returns:
            Raw reasoning text from the LLM
        """
        if not self.reasoning_llm:
            logger.error("Reasoning LLM not available")
            return "Error: Reasoning LLM not initialized"
        
        try:
            # Create comprehensive reasoning prompt
            reasoning_prompt = self._create_reasoning_prompt(query, retrieved_contexts)
            
            if self.reasoning_llm["type"] == "deepseek":
                # Use DeepSeek
                response = self.reasoning_llm["client"].chat.completions.create(
                    model=self.reasoning_llm["model"],
                    messages=[
                        {"role": "system", "content": self._get_reasoning_system_prompt()},
                        {"role": "user", "content": reasoning_prompt}
                    ],
                    temperature=0.1,
                    max_tokens=2000
                )
                return response.choices[0].message.content
                
            elif self.reasoning_llm["type"] == "openai":
                # Use OpenAI
                response = self.reasoning_llm["client"].chat.completions.create(
                    model=self.reasoning_llm["model"],
                    messages=[
                        {"role": "system", "content": self._get_reasoning_system_prompt()},
                        {"role": "user", "content": reasoning_prompt}
                    ],
                    temperature=0.1,
                    max_tokens=2000
                )
                return response.choices[0].message.content
                
        except Exception as e:
            logger.error(f"Error in reasoning processing: {e}")
            return f"Error in reasoning: {str(e)}"
    
    def extract_key_information(self, text: str) -> Dict[str, Any]:
        """
        Extract structured key information from text using extraction LLM.
        
        Args:
            text: Text to extract information from
            
        Returns:
            Extracted structured information
        """
        if not self.extraction_llm:
            logger.error("Extraction LLM not available")
            return self._fallback_extraction(text)
        
        try:
            extraction_prompt = self._create_extraction_prompt(text)
            
            if self.extraction_llm["type"] == "gemini":
                # Use Gemini
                prompt = f"""System: {self._get_extraction_system_prompt()}

User: {extraction_prompt}"""
                
                response = self.extraction_llm["client"].generate_content(
                    prompt,
                    generation_config=genai.types.GenerationConfig(
                        temperature=0.1,
                        max_output_tokens=1000,
                    )
                )
                response_text = response.text
                
            elif self.extraction_llm["type"] == "openai":
                # Use OpenAI
                response = self.extraction_llm["client"].chat.completions.create(
                    model=self.extraction_llm["model"],
                    messages=[
                        {"role": "system", "content": self._get_extraction_system_prompt()},
                        {"role": "user", "content": extraction_prompt}
                    ],
                    temperature=0.1,
                    max_tokens=1000
                )
                response_text = response.choices[0].message.content
            
            # Try to parse JSON response
            try:
                return json.loads(response_text)
            except json.JSONDecodeError:
                logger.warning("Failed to parse JSON from extraction LLM")
                return self._fallback_extraction(text)
                
        except Exception as e:
            logger.error(f"Error in extraction: {e}")
            return self._fallback_extraction(text)
    
    def validate_decision(self, decision_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validate decision using validation LLM.
        
        Args:
            decision_data: Decision data to validate
            
        Returns:
            Validation result
        """
        if not self.validation_llm:
            logger.error("Validation LLM not available")
            return self._fallback_validation(decision_data)
        
        try:
            validation_prompt = self._create_validation_prompt(decision_data)
            
            if self.validation_llm["type"] == "gemini":
                # Use Gemini
                prompt = f"""System: {self._get_validation_system_prompt()}

User: {validation_prompt}"""
                
                response = self.validation_llm["client"].generate_content(
                    prompt,
                    generation_config=genai.types.GenerationConfig(
                        temperature=0.1,
                        max_output_tokens=800,
                    )
                )
                response_text = response.text
                
            elif self.validation_llm["type"] == "openai":
                # Use OpenAI
                response = self.validation_llm["client"].chat.completions.create(
                    model=self.validation_llm["model"],
                    messages=[
                        {"role": "system", "content": self._get_validation_system_prompt()},
                        {"role": "user", "content": validation_prompt}
                    ],
                    temperature=0.1,
                    max_tokens=800
                )
                response_text = response.choices[0].message.content
            
            try:
                return json.loads(response_text)
            except json.JSONDecodeError:
                logger.warning("Failed to parse JSON from validation LLM")
                return self._fallback_validation(decision_data)
                
        except Exception as e:
            logger.error(f"Error in validation: {e}")
            return self._fallback_validation(decision_data)
    
    def _create_reasoning_prompt(self, query: str, contexts: List[Dict[str, Any]]) -> str:
        """Create comprehensive reasoning prompt."""
        formatted_contexts = self._format_contexts_for_prompt(contexts)
        
        return f"""
Analyze this insurance claim and provide detailed reasoning:

CLAIM QUERY: {query}

RELEVANT POLICY CONTEXTS:
{formatted_contexts}

Please provide comprehensive analysis covering:
1. Coverage Assessment - Is this procedure/condition covered?
2. Eligibility Verification - Does the claimant meet all requirements?
3. Amount Calculation - What is the payable amount based on policy terms?
4. Final Decision - APPROVED/REJECTED/PARTIAL with detailed justification

Provide step-by-step reasoning with supporting evidence from the policy contexts.
        """
    
    def _format_contexts_for_prompt(self, contexts: List[Dict[str, Any]]) -> str:
        """Format retrieved contexts for LLM prompt."""
        formatted = []
        for i, context in enumerate(contexts[:5], 1):  # Limit to top 5 contexts
            text = context.get('text', '')
            level = context.get('level', 'unknown')
            score = context.get('score', 0)
            
            formatted.append(f"Context {i} (Level: {level}, Relevance: {score:.3f}):\n{text}\n")
        
        return "\n".join(formatted)
    
    def _get_reasoning_system_prompt(self) -> str:
        """Get system prompt for reasoning LLM."""
        return """You are an expert insurance claim analyst with deep knowledge of insurance policies, regulations, and claim processing procedures. 

Your task is to analyze insurance claims and provide detailed, step-by-step reasoning that leads to accurate decisions. Consider all relevant factors including:
- Policy coverage terms and conditions
- Exclusions and limitations
- Regulatory requirements
- Medical necessity and appropriateness
- Geographic and demographic factors

Always provide clear reasoning chains with supporting evidence."""
    
    def _create_extraction_prompt(self, text: str) -> str:
        """Create extraction prompt for structured information."""
        return f"""
Extract key structured information from this insurance reasoning text:

TEXT: {text}

Extract and return JSON with these fields:
{{
    "decision": "APPROVED/REJECTED/PARTIAL/PENDING",
    "confidence_score": 0.0-1.0,
    "reasoning_chain": [
        {{
            "step": "step_name",
            "analysis": "detailed_analysis",
            "conclusion": "step_conclusion",
            "confidence": 0.0-1.0,
            "evidence": ["supporting_evidence_1", "supporting_evidence_2"]
        }}
    ],
    "amount_calculation": {{
        "base_amount": "amount_if_applicable",
        "deductible": "deductible_amount",
        "coverage_percentage": "percentage",
        "final_amount": "calculated_amount"
    }},
    "supporting_clauses": ["clause_1", "clause_2"],
    "justification": "overall_justification"
}}

Ensure all monetary amounts include currency symbol (₹).
        """
    
    def _get_extraction_system_prompt(self) -> str:
        """Get system prompt for extraction LLM."""
        return """You are a data extraction specialist focused on insurance claim analysis. Extract structured information from reasoning text and format it as valid JSON. Be precise and ensure all extracted data is accurate and properly formatted."""
    
    def _create_validation_prompt(self, decision_data: Dict[str, Any]) -> str:
        """Create validation prompt for decision validation."""
        return f"""
Validate this insurance decision for completeness, accuracy, and compliance:

DECISION DATA: {json.dumps(decision_data, indent=2)}

Check for:
1. Decision consistency with reasoning
2. Completeness of required fields
3. Logical flow of reasoning steps
4. Appropriate confidence scoring
5. Regulatory compliance

Return JSON with validation result:
{{
    "is_valid": true/false,
    "validation_score": 0.0-1.0,
    "issues": ["issue_1", "issue_2"],
    "recommendations": ["recommendation_1", "recommendation_2"],
    "compliance_check": {{
        "regulatory_compliant": true/false,
        "documentation_complete": true/false,
        "reasoning_sound": true/false
    }}
}}
        """
    
    def _get_validation_system_prompt(self) -> str:
        """Get system prompt for validation LLM."""
        return """You are a quality assurance specialist for insurance claim decisions. Your role is to validate decisions for accuracy, completeness, and regulatory compliance. Identify any issues and provide recommendations for improvement."""
    
    def _fallback_extraction(self, text: str) -> Dict[str, Any]:
        """Fallback extraction using rule-based approach."""
        decision = "PENDING"
        if "APPROVED" in text.upper():
            decision = "APPROVED"
        elif "REJECTED" in text.upper():
            decision = "REJECTED"
        elif "PARTIAL" in text.upper():
            decision = "PARTIAL"
        
        return {
            "decision": decision,
            "confidence_score": 0.5,
            "reasoning_chain": [{"step": "Fallback Analysis", "analysis": text[:500], "conclusion": decision, "confidence": 0.5, "evidence": []}],
            "amount_calculation": None,
            "supporting_clauses": [],
            "justification": "Fallback extraction due to LLM parsing error"
        }
    
    def _fallback_validation(self, decision_data: Dict[str, Any]) -> Dict[str, Any]:
        """Fallback validation using basic checks."""
        required_fields = ["decision", "confidence_score", "justification"]
        has_required = all(field in decision_data for field in required_fields)
        
        return {
            "is_valid": has_required,
            "validation_score": 0.7 if has_required else 0.3,
            "issues": [] if has_required else ["Missing required fields"],
            "recommendations": ["Manual review recommended"],
            "compliance_check": {
                "regulatory_compliant": True,
                "documentation_complete": has_required,
                "reasoning_sound": True
            }
        }
    
    def get_active_models(self) -> Dict[str, str]:
        """Get information about which models are currently active."""
        return self.active_models.copy()


class PolicyReasoningChain:
    """
    Specialized reasoning chain for insurance policy decisions using multi-LLM pipeline.
    """
    
    def __init__(self, llm_pipeline: Optional[MultiLLMReasoningPipeline] = None):
        """Initialize policy reasoning chain with multi-LLM pipeline."""
        self.llm_pipeline = llm_pipeline or MultiLLMReasoningPipeline()
        self.reasoning_steps = []
        self.start_time = time.time()
        
        logger.info(f"Policy Reasoning Chain initialized with models: {self.llm_pipeline.get_active_models()}")
    
    def reason_through_policy(self, query_info: Dict[str, Any], 
                            policy_contexts: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Execute complete reasoning chain for policy decision using multi-LLM setup."""
        try:
            logger.info("Starting policy reasoning chain with multi-LLM pipeline")
            
            # Get the original query from query_info
            original_query = query_info.get('semantic_query', '') or query_info.get('keyword_query', '')
            
            # Step 1: Use reasoning LLM for comprehensive analysis
            reasoning_result = self.llm_pipeline.process_with_reasoning(original_query, policy_contexts)
            
            # Step 2: Use extraction LLM to parse the reasoning
            extracted_info = self.llm_pipeline.extract_key_information(reasoning_result)
            
            # Step 3: Use validation LLM to validate the decision
            validation_result = self.llm_pipeline.validate_decision(extracted_info)
            
            # Compile final result
            processing_time = time.time() - self.start_time
            
            final_result = {
                "decision": extracted_info.get('decision', 'PENDING'),
                "confidence_score": extracted_info.get('confidence_score', 0.5),
                "reasoning_chain": extracted_info.get('reasoning_chain', []),
                "supporting_clauses": extracted_info.get('supporting_clauses', []),
                "justification": extracted_info.get('justification', reasoning_result[:500]),
                "amount_calculation": extracted_info.get('amount_calculation'),
                "processing_time": round(processing_time, 3),
                "timestamp": datetime.now().isoformat(),
                "validation": validation_result,
                "metadata": {
                    "llm_models_used": list(self.llm_pipeline.get_active_models().values()),
                    "processing_time_seconds": processing_time,
                    "reasoning_steps_completed": len(extracted_info.get('reasoning_chain', []))
                }
            }
            
            logger.info(f"Policy reasoning completed: {final_result['decision']} using models {self.llm_pipeline.get_active_models()}")
            return final_result
            
        except Exception as e:
            logger.error(f"Error in policy reasoning chain: {e}")
            return {
                "decision": "ERROR",
                "confidence_score": 0.0,
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            }


def generate_final_decision_json(query: str, retrieved_contexts: List[Dict[str, Any]], 
                               query_info: Dict[str, Any]) -> Dict[str, Any]:
    """
    Generate final decision JSON using the multi-LLM pipeline.
    
    Args:
        query: Original user query
        retrieved_contexts: Retrieved policy contexts
        query_info: Extracted query information
        
    Returns:
        Complete decision result as JSON
    """
    try:
        logger.info("Generating final decision using multi-LLM pipeline (DeepSeek + Gemini + OpenAI fallback)")
        
        # Initialize reasoning chain with multi-LLM pipeline
        reasoning_chain = PolicyReasoningChain()
        
        # Execute complete reasoning
        decision_result = reasoning_chain.reason_through_policy(query_info, retrieved_contexts)
        
        # Store the result
        _store_decision_result(decision_result)
        
        logger.info(f"Final decision generated: {decision_result.get('decision', 'UNKNOWN')} using {reasoning_chain.llm_pipeline.get_active_models()}")
        return decision_result
        
    except Exception as e:
        logger.error(f"Error generating final decision: {e}")
        return {
            "decision": "ERROR",
            "confidence_score": 0.0,
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }


def _store_decision_result(decision_json: Dict[str, Any]) -> None:
    """Store decision result to file."""
    try:
        storage_dir = Path("decision_results")
        storage_dir.mkdir(exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"multi_llm_decision_result_{timestamp}.json"
        filepath = storage_dir / filename
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(decision_json, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Multi-LLM decision result stored to: {filepath}")
        
    except Exception as e:
        logger.error(f"Error storing decision result: {e}")


def main():
    """
    Example usage of the Multi-LLM Reasoning Pipeline.
    """
    print("Multi-LLM Insurance Reasoning Pipeline (DeepSeek + Gemini + OpenAI)")
    print("=" * 80)
    
    try:
        # Initialize pipeline
        pipeline = MultiLLMReasoningPipeline()
        
        print(f"Active Models: {pipeline.get_active_models()}")
        print("-" * 40)
        
        # Test query
        test_query = "46M, knee surgery, Pune, 3-month policy"
        
        # Mock retrieved contexts
        mock_contexts = [
            {
                "chunk_id": "clause_knee_surgery_001",
                "text": "Knee surgery is covered under orthopedic procedures with 80% coverage after deductible. Waiting period: 2 years for pre-existing conditions.",
                "level": "clause",
                "score": 0.92
            }
        ]
        
        # Mock query info
        mock_query_info = {
            "demographic": {"age": 46, "gender": "male"},
            "medical": {"procedure": "knee surgery", "procedure_type": "surgery"},
            "geographic": {"location": "Pune", "region_code": "MH-02"},
            "policy": {"duration": "3 months", "policy_status": "new"},
            "semantic_query": test_query
        }
        
        print(f"Processing query: {test_query}")
        
        # Generate decision
        result = generate_final_decision_json(test_query, mock_contexts, mock_query_info)
        
        # Display results
        print(f"\nFINAL DECISION: {result.get('decision', 'UNKNOWN')}")
        print(f"Confidence Score: {result.get('confidence_score', 0):.3f}")
        print(f"Processing Time: {result.get('processing_time', 0):.3f}s")
        print(f"Models Used: {result.get('metadata', {}).get('llm_models_used', [])}")
        
        if result.get('reasoning_chain'):
            print(f"\nReasoning Steps: {len(result['reasoning_chain'])}")
            for i, step in enumerate(result['reasoning_chain'][:3], 1):
                print(f"  {i}. {step.get('step', 'Unknown')}: {step.get('conclusion', 'N/A')}")
        
        print(f"\n✅ Multi-LLM pipeline demonstration completed!")
        
    except Exception as e:
        logger.error(f"Pipeline demonstration failed: {e}")
        print(f"❌ Error: {e}")


if __name__ == "__main__":
    main()