"""
Reasoning LLM Pipeline for Insurance Decision Making

This module implements a sophisticated multi-LLM reasoning pipeline that orchestrates
inference across multiple language models to make auditable insurance decisions using
Chain-of-Thought reasoning.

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


class ReasoningLLMPipeline:
    """
    Multi-LLM orchestration pipeline for complex insurance decision reasoning.
    
    Coordinates between reasoning, extraction, and validation LLMs to provide
    comprehensive and auditable insurance decisions.
    """
    
    def __init__(self, storage_dir: str = "decision_results"):
        """
        Initialize the Reasoning LLM Pipeline.
        
        Args:
            storage_dir: Directory to store decision results
        """
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(exist_ok=True)
        
        # Initialize LLM clients
        self.reasoning_llm = self._init_reasoning_llm()
        self.extraction_llm = self._init_extraction_llm()
        self.validation_llm = self._init_validation_llm()
        
        logger.info("Reasoning LLM Pipeline initialized")
    
    def _init_reasoning_llm(self) -> Optional[openai.OpenAI]:
        """Initialize the primary reasoning LLM (DeepSeek-R1 or equivalent)."""
        try:
            # For demonstration, using OpenAI GPT-4 as reasoning LLM
            # In production, replace with DeepSeek-R1 API
            api_key = os.getenv('OPENAI_API_KEY') or os.getenv('DEEPSEEK_API_KEY')
            if not api_key:
                logger.warning("No API key found for reasoning LLM")
                return None
            
            # Initialize OpenAI client with custom configuration to avoid proxy issues
            try:
                import httpx
                http_client = httpx.Client(timeout=30.0)
                client = openai.OpenAI(api_key=api_key, http_client=http_client)
            except Exception:
                client = openai.OpenAI(api_key=api_key)
            logger.info("Reasoning LLM initialized (GPT-4 as placeholder for DeepSeek-R1)")
            return client
            
        except Exception as e:
            logger.error(f"Failed to initialize reasoning LLM: {e}")
            return None
    
    def _init_extraction_llm(self) -> Optional[openai.OpenAI]:
        """Initialize the extraction LLM (Llama-3.1-70B or equivalent)."""
        try:
            # For demonstration, using OpenAI GPT-3.5 as extraction LLM
            # In production, replace with Llama-3.1-70B API
            api_key = os.getenv('OPENAI_API_KEY') or os.getenv('LLAMA_API_KEY')
            if not api_key:
                logger.warning("No API key found for extraction LLM")
                return None
            
            # Initialize OpenAI client with custom configuration to avoid proxy issues
            try:
                import httpx
                http_client = httpx.Client(timeout=30.0)
                client = openai.OpenAI(api_key=api_key, http_client=http_client)
            except Exception:
                client = openai.OpenAI(api_key=api_key)
            logger.info("Extraction LLM initialized (GPT-3.5 as placeholder for Llama-3.1)")
            return client
            
        except Exception as e:
            logger.error(f"Failed to initialize extraction LLM: {e}")
            return None
    
    def _init_validation_llm(self) -> Optional[openai.OpenAI]:
        """Initialize the validation LLM (Claude-3.5-Sonnet or equivalent)."""
        try:
            # For demonstration, using OpenAI GPT-4 as validation LLM
            # In production, replace with Claude-3.5-Sonnet API
            api_key = os.getenv('OPENAI_API_KEY') or os.getenv('CLAUDE_API_KEY')
            if not api_key:
                logger.warning("No API key found for validation LLM")
                return None
            
            # Initialize OpenAI client with custom configuration to avoid proxy issues
            try:
                import httpx
                http_client = httpx.Client(timeout=30.0)
                client = openai.OpenAI(api_key=api_key, http_client=http_client)
            except Exception:
                client = openai.OpenAI(api_key=api_key)
            logger.info("Validation LLM initialized (GPT-4 as placeholder for Claude-3.5)")
            return client
            
        except Exception as e:
            logger.error(f"Failed to initialize validation LLM: {e}")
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
            
            # Call reasoning LLM
            response = self.reasoning_llm.chat.completions.create(
                model="gpt-4",  # Replace with "deepseek-r1-distill-llama-70b" in production
                messages=[
                    {"role": "system", "content": self._get_reasoning_system_prompt()},
                    {"role": "user", "content": reasoning_prompt}
                ],
                temperature=0.1,
                max_tokens=2000
            )
            
            reasoning_text = response.choices[0].message.content
            logger.info("Reasoning LLM processing completed")
            return reasoning_text
            
        except Exception as e:
            logger.error(f"Error in reasoning LLM processing: {e}")
            return f"Error in reasoning: {str(e)}"
    
    def extract_key_information(self, text: str) -> Dict[str, Any]:
        """
        Extract key information using the extraction LLM.
        
        Args:
            text: Text to extract information from
            
        Returns:
            Dictionary of extracted key information
        """
        if not self.extraction_llm:
            logger.warning("Extraction LLM not available, using fallback")
            return self._fallback_extraction(text)
        
        try:
            extraction_prompt = self._create_extraction_prompt(text)
            
            response = self.extraction_llm.chat.completions.create(
                model="gpt-3.5-turbo",  # Replace with "llama-3.1-70b-instruct" in production
                messages=[
                    {"role": "system", "content": self._get_extraction_system_prompt()},
                    {"role": "user", "content": extraction_prompt}
                ],
                temperature=0.1,
                max_tokens=500
            )
            
            extraction_text = response.choices[0].message.content
            
            # Parse JSON response
            try:
                extracted_info = json.loads(extraction_text)
                return extracted_info
            except json.JSONDecodeError:
                logger.warning("Failed to parse extraction JSON, using fallback")
                return self._fallback_extraction(text)
                
        except Exception as e:
            logger.error(f"Error in extraction LLM: {e}")
            return self._fallback_extraction(text)
    
    def validate_decision(self, decision_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validate the decision using the validation LLM.
        
        Args:
            decision_data: Decision data to validate
            
        Returns:
            Validation results with confidence score and recommendations
        """
        if not self.validation_llm:
            logger.warning("Validation LLM not available, using fallback")
            return self._fallback_validation(decision_data)
        
        try:
            validation_prompt = self._create_validation_prompt(decision_data)
            
            response = self.validation_llm.chat.completions.create(
                model="gpt-4",  # Replace with "claude-3.5-sonnet" in production
                messages=[
                    {"role": "system", "content": self._get_validation_system_prompt()},
                    {"role": "user", "content": validation_prompt}
                ],
                temperature=0.1,
                max_tokens=800
            )
            
            validation_text = response.choices[0].message.content
            
            # Parse validation response
            try:
                validation_result = json.loads(validation_text)
                return validation_result
            except json.JSONDecodeError:
                logger.warning("Failed to parse validation JSON, using fallback")
                return self._fallback_validation(decision_data)
                
        except Exception as e:
            logger.error(f"Error in validation LLM: {e}")
            return self._fallback_validation(decision_data)
    
    def _create_reasoning_prompt(self, query: str, contexts: List[Dict[str, Any]]) -> str:
        """Create comprehensive reasoning prompt for the LLM."""
        context_text = self._format_contexts_for_prompt(contexts)
        
        prompt = f"""
You are an expert insurance claims analyst. Analyze the following insurance query against the provided policy contexts and provide detailed reasoning for your decision.

QUERY: {query}

POLICY CONTEXTS:
{context_text}

Please provide a comprehensive analysis following these steps:

1. POLICY COVERAGE ANALYSIS
   - Identify which specific procedures/conditions are covered
   - Note any exclusions or limitations
   - Reference specific policy clauses

2. ELIGIBILITY ASSESSMENT  
   - Check demographic requirements (age, gender)
   - Verify policy status and duration requirements
   - Assess any waiting periods or pre-conditions

3. AMOUNT CALCULATION
   - Calculate coverage amounts based on procedure and location
   - Apply any deductibles or co-payments
   - Consider policy limits and caps

4. FINAL DECISION
   - Synthesize all factors into a clear decision (APPROVED/REJECTED/PARTIAL)
   - Provide detailed justification
   - List supporting policy clauses

Use clear, logical reasoning and cite specific policy sections. Be thorough but concise.
        """
        
        return prompt.strip()
    
    def _format_contexts_for_prompt(self, contexts: List[Dict[str, Any]]) -> str:
        """Format retrieved contexts for inclusion in prompts."""
        formatted_contexts = []
        
        for i, context in enumerate(contexts, 1):
            chunk_id = context.get('chunk_id', f'context_{i}')
            level = context.get('level', 'unknown')
            text = context.get('text', '')
            
            formatted_contexts.append(f"""
Context {i} (ID: {chunk_id}, Level: {level}):
{text}
            """.strip())
        
        return "\n\n".join(formatted_contexts)
    
    def _get_reasoning_system_prompt(self) -> str:
        """Get system prompt for reasoning LLM."""
        return """You are an expert insurance claims analyst with deep knowledge of insurance policies, medical procedures, and claims processing. Your role is to analyze insurance claims systematically and provide detailed, auditable reasoning for decisions.

Key principles:
- Always base decisions on specific policy language
- Consider all relevant factors (coverage, eligibility, amounts)
- Provide clear, logical reasoning chains
- Be conservative when policy language is ambiguous
- Cite specific policy sections and clauses
- Consider geographic and demographic factors"""
    
    def _create_extraction_prompt(self, text: str) -> str:
        """Create extraction prompt for key information."""
        return f"""
Extract key insurance-related information from the following text and return as JSON:

TEXT: {text}

Extract and return JSON with these fields:
{{
    "procedures_mentioned": ["list of medical procedures"],
    "coverage_amounts": ["list of monetary amounts"],
    "policy_clauses": ["list of specific policy references"],
    "decision_factors": ["list of key decision factors"],
    "geographic_references": ["list of locations mentioned"]
}}

Only include information explicitly mentioned in the text.
        """
    
    def _get_extraction_system_prompt(self) -> str:
        """Get system prompt for extraction LLM."""
        return """You are a specialized information extraction system for insurance documents. Extract only factual information that is explicitly stated in the provided text. Do not infer or add information not directly present."""
    
    def _create_validation_prompt(self, decision_data: Dict[str, Any]) -> str:
        """Create validation prompt for decision review."""
        return f"""
Review the following insurance decision for accuracy, completeness, and logical consistency:

DECISION DATA:
{json.dumps(decision_data, indent=2)}

Provide validation results as JSON:
{{
    "is_valid": true/false,
    "confidence_score": 0.0-1.0,
    "validation_issues": ["list of any issues found"],
    "recommendations": ["list of recommendations for improvement"],
    "decision_consistency": "assessment of logical consistency",
    "evidence_strength": "assessment of supporting evidence"
}}
        """
    
    def _get_validation_system_prompt(self) -> str:
        """Get system prompt for validation LLM."""
        return """You are a senior insurance claims reviewer responsible for validating insurance decisions. Your role is to ensure decisions are accurate, well-reasoned, and consistent with policy requirements. Focus on logical consistency, evidence strength, and decision quality."""
    
    def _fallback_extraction(self, text: str) -> Dict[str, Any]:
        """Fallback extraction when LLM is not available."""
        # Simple rule-based extraction
        import re
        
        procedures = re.findall(r'\b(?:surgery|scan|treatment|procedure|therapy)\b', text.lower())
        amounts = re.findall(r'\$[\d,]+|\d+\s*(?:rupees|dollars)', text.lower())
        
        return {
            "procedures_mentioned": list(set(procedures)),
            "coverage_amounts": amounts,
            "policy_clauses": [],
            "decision_factors": ["fallback extraction used"],
            "geographic_references": []
        }
    
    def _fallback_validation(self, decision_data: Dict[str, Any]) -> Dict[str, Any]:
        """Fallback validation when LLM is not available."""
        return {
            "is_valid": True,
            "confidence_score": 0.7,
            "validation_issues": ["Validation LLM not available - using fallback"],
            "recommendations": ["Manual review recommended"],
            "decision_consistency": "Cannot assess without validation LLM",
            "evidence_strength": "Cannot assess without validation LLM"
        }


class PolicyReasoningChain:
    """
    Chain-of-Thought reasoning pipeline for systematic policy analysis.
    
    Implements structured reasoning steps to analyze insurance claims
    in a transparent and auditable manner.
    """
    
    def __init__(self, llm_pipeline: Optional[ReasoningLLMPipeline] = None):
        """
        Initialize the Policy Reasoning Chain.
        
        Args:
            llm_pipeline: Optional LLM pipeline for enhanced reasoning
        """
        self.llm_pipeline = llm_pipeline
        self.reasoning_steps = []
        
        # Configuration for different procedure types and locations
        self.procedure_coverage_rates = {
            'knee surgery': {'base_coverage': 0.8, 'max_amount': 500000},
            'mri scan': {'base_coverage': 0.9, 'max_amount': 50000},
            'cataract surgery': {'base_coverage': 0.85, 'max_amount': 100000},
            'heart surgery': {'base_coverage': 0.9, 'max_amount': 1000000},
            'appendectomy': {'base_coverage': 0.95, 'max_amount': 200000}
        }
        
        self.location_multipliers = {
            'mumbai': 1.3, 'delhi': 1.2, 'bangalore': 1.1, 
            'pune': 1.0, 'chennai': 1.1, 'hyderabad': 1.05
        }
        
        logger.info("Policy Reasoning Chain initialized")
    
    def reason_through_policy(self, query_info: Dict[str, Any], 
                            policy_contexts: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Execute complete chain-of-thought reasoning for policy decision.
        
        Args:
            query_info: Structured query information from extraction
            policy_contexts: Retrieved policy contexts
            
        Returns:
            Dictionary with reasoning chain and final decision
        """
        start_time = time.time()
        self.reasoning_steps = []
        
        try:
            logger.info("Starting chain-of-thought policy reasoning")
            
            # Step 1: Policy Coverage Analysis
            coverage_analysis = self.analyze_coverage(
                query_info.get('medical', {}), 
                policy_contexts
            )
            self.reasoning_steps.append(coverage_analysis)
            
            # Step 2: Eligibility Assessment
            eligibility_assessment = self.check_eligibility(
                query_info.get('demographic', {}),
                query_info.get('policy', {}),
                policy_contexts
            )
            self.reasoning_steps.append(eligibility_assessment)
            
            # Step 3: Amount Calculation
            amount_calculation = self.calculate_amounts(
                query_info.get('medical', {}),
                query_info.get('geographic', {}),
                policy_contexts
            )
            self.reasoning_steps.append(amount_calculation)
            
            # Step 4: Final Decision Formulation
            final_decision = self.make_final_decision(self.reasoning_steps)
            self.reasoning_steps.append(final_decision)
            
            processing_time = time.time() - start_time
            
            result = {
                'reasoning_chain': self.reasoning_steps,
                'final_decision': final_decision.conclusion,
                'confidence_score': self._calculate_overall_confidence(),
                'processing_time': processing_time
            }
            
            logger.info(f"Chain-of-thought reasoning completed in {processing_time:.3f}s")
            return result
            
        except Exception as e:
            logger.error(f"Error in chain-of-thought reasoning: {e}")
            return {
                'reasoning_chain': self.reasoning_steps,
                'final_decision': 'ERROR',
                'error': str(e),
                'processing_time': time.time() - start_time
            }
    
    def analyze_coverage(self, medical_info: Dict[str, Any], 
                        policy_contexts: List[Dict[str, Any]]) -> ReasoningStep:
        """
        Analyze policy coverage for the medical procedure.
        
        Args:
            medical_info: Medical information from query
            policy_contexts: Policy context documents
            
        Returns:
            ReasoningStep with coverage analysis
        """
        procedure = medical_info.get('procedure', '').lower()
        procedure_type = medical_info.get('procedure_type', '')
        
        # Analyze policy contexts for coverage information
        coverage_evidence = []
        is_covered = False
        coverage_percentage = 0.0
        
        for context in policy_contexts:
            context_text = context.get('text', '').lower()
            
            # Check for explicit procedure coverage
            if procedure and procedure in context_text:
                coverage_evidence.append(f"Procedure '{procedure}' mentioned in {context.get('chunk_id', 'policy')}")
                is_covered = True
            
            # Check for procedure type coverage
            if procedure_type and procedure_type.lower() in context_text:
                coverage_evidence.append(f"Procedure type '{procedure_type}' covered in {context.get('chunk_id', 'policy')}")
                is_covered = True
            
            # Look for coverage keywords
            coverage_keywords = ['covered', 'benefits', 'eligible', 'included']
            if any(keyword in context_text for keyword in coverage_keywords):
                if procedure in context_text or procedure_type.lower() in context_text:
                    coverage_evidence.append(f"Coverage confirmed in {context.get('chunk_id', 'policy')}")
                    is_covered = True
        
        # Determine coverage percentage based on procedure
        if is_covered and procedure in self.procedure_coverage_rates:
            coverage_percentage = self.procedure_coverage_rates[procedure]['base_coverage']
        elif is_covered:
            coverage_percentage = 0.8  # Default coverage rate
        
        # Formulate analysis
        if is_covered:
            analysis = f"The procedure '{procedure}' is covered under the policy. Coverage rate: {coverage_percentage*100}%"
            conclusion = f"COVERED at {coverage_percentage*100}% rate"
            confidence = 0.9
        else:
            analysis = f"The procedure '{procedure}' is not explicitly covered in the available policy contexts."
            conclusion = "NOT COVERED"
            confidence = 0.8
        
        return ReasoningStep(
            step_name="Policy Coverage Analysis",
            analysis=analysis,
            conclusion=conclusion,
            confidence=confidence,
            supporting_evidence=coverage_evidence,
            timestamp=datetime.now().isoformat()
        )
    
    def check_eligibility(self, demographic_info: Dict[str, Any], 
                         policy_info: Dict[str, Any],
                         policy_contexts: List[Dict[str, Any]]) -> ReasoningStep:
        """
        Check eligibility based on demographics and policy status.
        
        Args:
            demographic_info: Demographic information
            policy_info: Policy information
            policy_contexts: Policy context documents
            
        Returns:
            ReasoningStep with eligibility assessment
        """
        age = demographic_info.get('age')
        gender = demographic_info.get('gender')
        policy_duration = policy_info.get('duration')
        policy_status = policy_info.get('policy_status')
        
        eligibility_checks = []
        is_eligible = True
        eligibility_issues = []
        
        # Age eligibility check
        if age:
            if age < 18:
                eligibility_issues.append("Age below minimum requirement (18 years)")
                is_eligible = False
            elif age > 80:
                eligibility_issues.append("Age above maximum coverage limit (80 years)")
                is_eligible = False
            else:
                eligibility_checks.append(f"Age {age} within eligible range (18-80)")
        
        # Policy status check
        if policy_status:
            if policy_status == 'new' and policy_duration:
                if '3 month' in policy_duration.lower():
                    eligibility_issues.append("Waiting period may apply for new policies")
                    # Don't mark as ineligible, but note the waiting period
                eligibility_checks.append(f"Policy status: {policy_status}")
        
        # Check policy contexts for specific eligibility criteria
        for context in policy_contexts:
            context_text = context.get('text', '').lower()
            
            # Look for age restrictions
            if 'age' in context_text and ('minimum' in context_text or 'maximum' in context_text):
                eligibility_checks.append(f"Age restrictions found in {context.get('chunk_id', 'policy')}")
            
            # Look for waiting periods
            if 'waiting period' in context_text or 'waiting' in context_text:
                eligibility_checks.append(f"Waiting period clause in {context.get('chunk_id', 'policy')}")
        
        # Formulate assessment
        if is_eligible and not eligibility_issues:
            analysis = "All eligibility criteria are met based on available information."
            conclusion = "ELIGIBLE"
            confidence = 0.9
        elif is_eligible and eligibility_issues:
            analysis = f"Generally eligible, but note: {'; '.join(eligibility_issues)}"
            conclusion = "ELIGIBLE WITH CONDITIONS"
            confidence = 0.7
        else:
            analysis = f"Eligibility issues identified: {'; '.join(eligibility_issues)}"
            conclusion = "NOT ELIGIBLE"
            confidence = 0.85
        
        return ReasoningStep(
            step_name="Eligibility Assessment",
            analysis=analysis,
            conclusion=conclusion,
            confidence=confidence,
            supporting_evidence=eligibility_checks,
            timestamp=datetime.now().isoformat()
        )
    
    def calculate_amounts(self, medical_info: Dict[str, Any], 
                         geographic_info: Dict[str, Any],
                         policy_contexts: List[Dict[str, Any]]) -> ReasoningStep:
        """
        Calculate coverage amounts based on procedure and location.
        
        Args:
            medical_info: Medical information
            geographic_info: Geographic information
            policy_contexts: Policy context documents
            
        Returns:
            ReasoningStep with amount calculations
        """
        procedure = medical_info.get('procedure', '').lower()
        location = geographic_info.get('location', '').lower()
        
        calculation_details = []
        base_amount = 0
        location_multiplier = 1.0
        final_amount = 0
        
        # Get base coverage amount
        if procedure in self.procedure_coverage_rates:
            base_amount = self.procedure_coverage_rates[procedure]['max_amount']
            calculation_details.append(f"Base coverage for '{procedure}': ₹{base_amount:,}")
        else:
            base_amount = 100000  # Default amount
            calculation_details.append(f"Default coverage amount: ₹{base_amount:,}")
        
        # Apply location multiplier
        if location in self.location_multipliers:
            location_multiplier = self.location_multipliers[location]
            calculation_details.append(f"Location multiplier for {location.title()}: {location_multiplier}x")
        else:
            calculation_details.append("Standard location rates applied")
        
        # Calculate final amount
        final_amount = int(base_amount * location_multiplier)
        calculation_details.append(f"Final calculated amount: ₹{final_amount:,}")
        
        # Check policy contexts for specific amounts
        policy_amounts = []
        for context in policy_contexts:
            context_text = context.get('text', '')
            
            # Look for monetary amounts in policy text
            import re
            amounts = re.findall(r'₹[\d,]+|\$[\d,]+|\d+\s*(?:rupees|lakh|crore)', context_text)
            if amounts:
                policy_amounts.extend(amounts)
                calculation_details.append(f"Policy amounts found in {context.get('chunk_id', 'policy')}: {', '.join(amounts)}")
        
        analysis = f"Amount calculation based on procedure type, location, and policy terms. {' '.join(calculation_details)}"
        conclusion = f"CALCULATED AMOUNT: ₹{final_amount:,}"
        
        return ReasoningStep(
            step_name="Amount Calculation",
            analysis=analysis,
            conclusion=conclusion,
            confidence=0.8,
            supporting_evidence=calculation_details,
            timestamp=datetime.now().isoformat()
        )
    
    def make_final_decision(self, reasoning_steps: List[ReasoningStep]) -> ReasoningStep:
        """
        Synthesize all reasoning steps into a final decision.
        
        Args:
            reasoning_steps: List of completed reasoning steps
            
        Returns:
            ReasoningStep with final decision
        """
        # Extract conclusions from each step
        coverage_step = next((step for step in reasoning_steps if step.step_name == "Policy Coverage Analysis"), None)
        eligibility_step = next((step for step in reasoning_steps if step.step_name == "Eligibility Assessment"), None)
        amount_step = next((step for step in reasoning_steps if step.step_name == "Amount Calculation"), None)
        
        decision_factors = []
        final_decision = DecisionType.REJECTED
        
        # Analyze coverage
        is_covered = False
        if coverage_step and "COVERED" in coverage_step.conclusion:
            is_covered = True
            decision_factors.append("Procedure is covered under policy")
        else:
            decision_factors.append("Procedure not covered under policy")
        
        # Analyze eligibility
        is_eligible = False
        if eligibility_step:
            if eligibility_step.conclusion == "ELIGIBLE":
                is_eligible = True
                decision_factors.append("All eligibility criteria met")
            elif eligibility_step.conclusion == "ELIGIBLE WITH CONDITIONS":
                is_eligible = True
                decision_factors.append("Eligible with conditions/waiting periods")
            else:
                decision_factors.append("Eligibility requirements not met")
        
        # Make final decision
        if is_covered and is_eligible:
            final_decision = DecisionType.APPROVED
            decision_rationale = "Claim approved based on coverage and eligibility confirmation"
        elif is_covered and not is_eligible:
            final_decision = DecisionType.REJECTED
            decision_rationale = "Claim rejected due to eligibility issues despite coverage"
        elif not is_covered:
            final_decision = DecisionType.REJECTED
            decision_rationale = "Claim rejected due to lack of coverage"
        else:
            final_decision = DecisionType.PENDING
            decision_rationale = "Insufficient information for final decision"
        
        # Include amount information
        calculated_amount = ""
        if amount_step and final_decision == DecisionType.APPROVED:
            calculated_amount = f" {amount_step.conclusion}"
        
        analysis = f"Final decision synthesis: {decision_rationale}. Decision factors: {'; '.join(decision_factors)}"
        conclusion = f"{final_decision.value}{calculated_amount}"
        
        return ReasoningStep(
            step_name="Final Decision Formulation",
            analysis=analysis,
            conclusion=conclusion,
            confidence=self._calculate_decision_confidence(reasoning_steps),
            supporting_evidence=decision_factors,
            timestamp=datetime.now().isoformat()
        )
    
    def _calculate_overall_confidence(self) -> float:
        """Calculate overall confidence score from all reasoning steps."""
        if not self.reasoning_steps:
            return 0.5
        
        confidences = [step.confidence for step in self.reasoning_steps if hasattr(step, 'confidence')]
        return sum(confidences) / len(confidences) if confidences else 0.5
    
    def _calculate_decision_confidence(self, reasoning_steps: List[ReasoningStep]) -> float:
        """Calculate confidence for the final decision."""
        # Weight different steps differently
        weights = {
            "Policy Coverage Analysis": 0.4,
            "Eligibility Assessment": 0.3,
            "Amount Calculation": 0.2,
            "Final Decision Formulation": 0.1
        }
        
        weighted_confidence = 0.0
        total_weight = 0.0
        
        for step in reasoning_steps:
            weight = weights.get(step.step_name, 0.1)
            weighted_confidence += step.confidence * weight
            total_weight += weight
        
        return weighted_confidence / total_weight if total_weight > 0 else 0.5


def generate_final_decision_json(query: str, retrieved_contexts: List[Dict[str, Any]], 
                               query_info: Dict[str, Any]) -> Dict[str, Any]:
    """
    Generate final structured decision JSON combining LLM reasoning and chain-of-thought.
    
    Args:
        query: Original user query
        retrieved_contexts: Retrieved policy contexts
        query_info: Structured query information
        
    Returns:
        Structured JSON with complete decision information
    """
    start_time = time.time()
    
    try:
        logger.info("Generating final decision JSON")
        
        # Initialize components
        reasoning_pipeline = ReasoningLLMPipeline()
        chain = PolicyReasoningChain(reasoning_pipeline)
        
        # Get LLM reasoning
        llm_reasoning = reasoning_pipeline.process_with_reasoning(query, retrieved_contexts)
        
        # Get chain-of-thought reasoning
        chain_result = chain.reason_through_policy(query_info, retrieved_contexts)
        
        # Extract key information using extraction LLM
        extracted_info = reasoning_pipeline.extract_key_information(llm_reasoning)
        
        # Validate decision using validation LLM
        decision_data_for_validation = {
            'decision': chain_result.get('final_decision', 'PENDING'),
            'reasoning_chain': [step.analysis for step in chain_result.get('reasoning_chain', [])],
            'query': query,
            'contexts_count': len(retrieved_contexts)
        }
        validation_result = reasoning_pipeline.validate_decision(decision_data_for_validation)
        
        # Extract amount calculation details
        amount_calculation = None
        amount_step = next((step for step in chain_result.get('reasoning_chain', []) 
                           if step.step_name == "Amount Calculation"), None)
        if amount_step:
            import re
            amounts = re.findall(r'₹[\d,]+', amount_step.conclusion)
            if amounts:
                amount_calculation = {
                    'calculated_amount': amounts[0],
                    'calculation_details': amount_step.analysis,
                    'confidence': amount_step.confidence
                }
        
        # Combine results into final JSON
        processing_time = time.time() - start_time
        
        final_json = {
            'decision': chain_result.get('final_decision', 'PENDING'),
            'justification': llm_reasoning,
            'reasoning_chain': [
                {
                    'step': step.step_name,
                    'analysis': step.analysis,
                    'conclusion': step.conclusion,
                    'confidence': step.confidence,
                    'evidence': step.supporting_evidence
                }
                for step in chain_result.get('reasoning_chain', [])
            ],
            'supporting_clauses': extracted_info.get('policy_clauses', []),
            'confidence_score': validation_result.get('confidence_score', chain_result.get('confidence_score', 0.5)),
            'amount_calculation': amount_calculation,
            'validation': {
                'is_valid': validation_result.get('is_valid', True),
                'validation_issues': validation_result.get('validation_issues', []),
                'recommendations': validation_result.get('recommendations', [])
            },
            'metadata': {
                'processing_time_seconds': round(processing_time, 3),
                'timestamp': datetime.now().isoformat(),
                'query': query,
                'contexts_analyzed': len(retrieved_contexts),
                'llm_models_used': ['reasoning_llm', 'extraction_llm', 'validation_llm']
            }
        }
        
        # Store decision result
        _store_decision_result(final_json)
        
        logger.info(f"Final decision JSON generated in {processing_time:.3f}s")
        return final_json
        
    except Exception as e:
        logger.error(f"Error generating final decision JSON: {e}")
        return {
            'decision': 'ERROR',
            'justification': f'Error in decision processing: {str(e)}',
            'reasoning_chain': [],
            'supporting_clauses': [],
            'confidence_score': 0.0,
            'error': str(e),
            'metadata': {
                'processing_time_seconds': time.time() - start_time,
                'timestamp': datetime.now().isoformat()
            }
        }


def _store_decision_result(decision_json: Dict[str, Any]) -> None:
    """Store decision result to file."""
    try:
        storage_dir = Path("decision_results")
        storage_dir.mkdir(exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"decision_result_{timestamp}.json"
        filepath = storage_dir / filename
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(decision_json, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Decision result stored to: {filepath}")
        
    except Exception as e:
        logger.error(f"Error storing decision result: {e}")


def main():
    """
    Example usage of the Reasoning LLM Pipeline.
    """
    print("Reasoning LLM Pipeline - Example Usage")
    print("=" * 60)
    
    try:
        # Sample data
        sample_query = "46M, knee surgery, Pune, 3-month policy"
        
        sample_contexts = [
            {
                'chunk_id': 'policy_xyz01',
                'text': 'COMPREHENSIVE GENERAL LIABILITY INSURANCE POLICY for manufacturing operations including coverage for bodily injury and property damage.',
                'level': 'policy'
            },
            {
                'chunk_id': 'clause_med01',
                'text': 'Knee surgery and orthopedic procedures are covered under medical benefits with prior authorization required.',
                'level': 'clause'
            }
        ]
        
        sample_query_info = {
            'demographic': {'age': 46, 'gender': 'male'},
            'medical': {'procedure': 'knee surgery', 'procedure_type': 'surgery'},
            'geographic': {'location': 'Pune', 'region_code': 'MH-02'},
            'policy': {'duration': '3 months', 'policy_status': 'new'}
        }
        
        print(f"Sample Query: {sample_query}")
        print(f"Contexts: {len(sample_contexts)} policy documents")
        print("-" * 40)
        
        # Generate decision
        decision_result = generate_final_decision_json(
            sample_query, sample_contexts, sample_query_info
        )
        
        # Display results
        print("DECISION RESULT:")
        print(f"Decision: {decision_result['decision']}")
        print(f"Confidence: {decision_result['confidence_score']:.3f}")
        print(f"Processing Time: {decision_result['metadata']['processing_time_seconds']}s")
        
        print(f"\nREASONING CHAIN:")
        for i, step in enumerate(decision_result['reasoning_chain'], 1):
            print(f"{i}. {step['step']}: {step['conclusion']}")
        
        if decision_result.get('amount_calculation'):
            print(f"\nAMOUNT: {decision_result['amount_calculation']['calculated_amount']}")
        
        print(f"\nComplete decision stored in decision_results/")
        
    except Exception as e:
        logger.error(f"Example execution failed: {e}")
        print(f"Error: {e}")


if __name__ == "__main__":
    main()