"""
Structured Output Generation & Decision Validation Pipeline

This module implements the final processing stage that converts reasoning pipeline outputs
into well-structured Pydantic models and performs comprehensive validation checks to ensure
policy compliance, regulatory adherence, and logical consistency.

Author: AI Assistant
Date: 2025
"""

import os
import json
import logging
import re
from typing import List, Optional, Dict, Any, Union
from datetime import datetime
from pathlib import Path
from enum import Enum

from pydantic import BaseModel, Field, validator
import openai
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DecisionType(str, Enum):
    """Enumeration for decision types."""
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    PARTIAL = "PARTIAL"
    REQUIRES_REVIEW = "REQUIRES_REVIEW"


class SupportingClause(BaseModel):
    """Model for supporting policy clauses."""
    clause_id: str = Field(..., description="Unique identifier for the clause")
    clause_text: str = Field(..., description="Text content of the clause")
    relevance_score: float = Field(..., ge=0.0, le=1.0, description="Relevance score (0-1)")
    clause_type: str = Field(..., description="Type of clause (coverage, exclusion, condition)")
    section: Optional[str] = Field(None, description="Policy section containing the clause")


class ExclusionApplied(BaseModel):
    """Model for exclusions applied to the decision."""
    exclusion_id: str = Field(..., description="Unique identifier for the exclusion")
    exclusion_text: str = Field(..., description="Text content of the exclusion")
    reason_applied: str = Field(..., description="Reason why this exclusion applies")
    impact: str = Field(..., description="Impact on the decision (full_denial, partial_reduction, etc.)")


class PolicyDecisionResponse(BaseModel):
    """
    Comprehensive structured response model for insurance policy decisions.
    
    This model ensures all decision outputs are well-typed, validated, and contain
    all necessary information for regulatory compliance and audit trails.
    """
    
    # Core decision information
    decision: DecisionType = Field(..., description="Final decision on the claim")
    confidence_score: float = Field(..., ge=0.0, le=1.0, description="Confidence in the decision (0-1)")
    amount: Optional[float] = Field(None, ge=0, description="Approved/calculated amount")
    currency: str = Field(default="INR", description="Currency for the amount")
    
    # Detailed justification and reasoning
    justification: str = Field(..., min_length=10, description="Detailed justification for the decision")
    reasoning_chain: List[str] = Field(..., min_items=1, description="Step-by-step reasoning chain")
    
    # Policy and regulatory information
    supporting_clauses: List[SupportingClause] = Field(
        default_factory=list, 
        description="Policy clauses supporting the decision"
    )
    exclusions_applied: List[ExclusionApplied] = Field(
        default_factory=list,
        description="Exclusions that affected the decision"
    )
    
    # Actionable information
    recommendations: List[str] = Field(
        default_factory=list,
        description="Recommendations for the claimant"
    )
    next_steps: List[str] = Field(
        default_factory=list,
        description="Required next steps to proceed"
    )
    
    # Metadata and audit information
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional metadata for audit and processing"
    )
    
    @validator('amount')
    def validate_amount_with_decision(cls, v, values):
        """Validate amount consistency with decision."""
        if 'decision' in values:
            decision = values['decision']
            if decision == DecisionType.APPROVED and v is None:
                raise ValueError("Approved decisions must have an amount")
            elif decision == DecisionType.REJECTED and v is not None and v > 0:
                logger.warning("Rejected decision has non-zero amount")
        return v
    
    @validator('reasoning_chain')
    def validate_reasoning_completeness(cls, v):
        """Ensure reasoning chain has minimum required steps."""
        required_keywords = ['coverage', 'eligibility', 'amount', 'decision']
        chain_text = ' '.join(v).lower()
        
        missing_keywords = [kw for kw in required_keywords if kw not in chain_text]
        if missing_keywords:
            logger.warning(f"Reasoning chain may be incomplete, missing: {missing_keywords}")
        
        return v
    
    class Config:
        """Pydantic configuration."""
        use_enum_values = True
        validate_assignment = True
        extra = "forbid"


class PolicyValidationSystem:
    """
    System for generating structured policy decision responses.
    
    Converts raw reasoning pipeline outputs into validated Pydantic models
    with proper data extraction and text enhancement using LLMs.
    """
    
    def __init__(self, storage_dir: str = "structured_responses"):
        """
        Initialize the Policy Validation System.
        
        Args:
            storage_dir: Directory to store structured responses
        """
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(exist_ok=True)
        
        # Initialize LLM client for text enhancement
        self.llm_client = self._init_llm_client()
        
        logger.info("Policy Validation System initialized")
    
    def _init_llm_client(self) -> Optional[openai.OpenAI]:
        """Initialize LLM client for text enhancement."""
        try:
            api_key = os.getenv('OPENAI_API_KEY')
            if not api_key:
                logger.warning("No OpenAI API key found for text enhancement")
                return None
            
            # Initialize OpenAI client with custom configuration to avoid proxy issues
            try:
                import httpx
                http_client = httpx.Client(timeout=30.0)
                client = openai.OpenAI(api_key=api_key, http_client=http_client)
            except Exception:
                client = openai.OpenAI(api_key=api_key)
            logger.info("LLM client initialized for text enhancement")
            return client
            
        except Exception as e:
            logger.error(f"Failed to initialize LLM client: {e}")
            return None
    
    def generate_structured_response(self, reasoning_result: Dict[str, Any], 
                                   contexts: List[Dict[str, Any]]) -> PolicyDecisionResponse:
        """
        Generate a structured PolicyDecisionResponse from reasoning pipeline output.
        
        Args:
            reasoning_result: Dictionary output from the reasoning pipeline containing:
                - decision: Final decision string
                - calculated_amount: Optional calculated amount
                - justification: Decision justification text
                - reasoning_chain: List of reasoning steps
                - confidence_score: Confidence in the decision
                - metadata: Additional metadata
            contexts: Retrieved policy contexts for supporting clause extraction
            
        Returns:
            Validated PolicyDecisionResponse instance
            
        Raises:
            ValueError: If required fields are missing from reasoning_result
        """
        try:
            logger.info("Generating structured policy decision response")
            
            # Extract core decision information
            decision = self._extract_decision(reasoning_result)
            amount = self._extract_amount(reasoning_result)
            confidence_score = reasoning_result.get('confidence_score', 0.5)
            
            # Extract and enhance justification
            justification = self._enhance_justification(reasoning_result.get('justification', ''))
            
            # Extract reasoning chain
            reasoning_chain = self._extract_reasoning_chain(reasoning_result)
            
            # Extract supporting clauses from contexts
            supporting_clauses = self.extract_supporting_clauses(contexts, reasoning_result)
            
            # Extract exclusions
            exclusions_applied = self.extract_exclusions(contexts, reasoning_result)
            
            # Generate recommendations and next steps
            recommendations = self._generate_recommendations(reasoning_result, decision)
            next_steps = self._generate_next_steps(reasoning_result, decision)
            
            # Prepare metadata
            metadata = self._prepare_metadata(reasoning_result)
            
            # Create and validate response
            response = PolicyDecisionResponse(
                decision=decision,
                confidence_score=confidence_score,
                amount=amount,
                justification=justification,
                reasoning_chain=reasoning_chain,
                supporting_clauses=supporting_clauses,
                exclusions_applied=exclusions_applied,
                recommendations=recommendations,
                next_steps=next_steps,
                metadata=metadata
            )
            
            # Store structured response
            self._store_structured_response(response)
            
            logger.info("Structured response generated successfully")
            return response
            
        except Exception as e:
            logger.error(f"Error generating structured response: {e}")
            raise
    
    def _extract_decision(self, reasoning_result: Dict[str, Any]) -> DecisionType:
        """Extract and normalize decision from reasoning result."""
        decision_str = reasoning_result.get('decision', 'REQUIRES_REVIEW').upper()
        
        # Handle various decision formats
        if 'APPROVED' in decision_str or 'APPROVE' in decision_str:
            return DecisionType.APPROVED
        elif 'REJECTED' in decision_str or 'REJECT' in decision_str or 'DENIED' in decision_str:
            return DecisionType.REJECTED
        elif 'PARTIAL' in decision_str:
            return DecisionType.PARTIAL
        else:
            return DecisionType.REQUIRES_REVIEW
    
    def _extract_amount(self, reasoning_result: Dict[str, Any]) -> Optional[float]:
        """Extract amount from reasoning result."""
        # Try direct amount field
        amount = reasoning_result.get('amount')
        if amount is not None:
            return float(amount)
        
        # Try calculated_amount field
        calc_amount = reasoning_result.get('calculated_amount')
        if calc_amount is not None:
            if isinstance(calc_amount, (int, float)):
                return float(calc_amount)
            elif isinstance(calc_amount, str):
                # Extract numeric value from string like "₹500,000"
                numeric_match = re.search(r'[\d,]+', calc_amount.replace(',', ''))
                if numeric_match:
                    try:
                        return float(numeric_match.group().replace(',', ''))
                    except ValueError:
                        pass
        
        # Try to extract from amount_calculation
        amount_calc = reasoning_result.get('amount_calculation', {})
        if isinstance(amount_calc, dict):
            calc_amount = amount_calc.get('calculated_amount')
            if calc_amount:
                numeric_match = re.search(r'[\d,]+', str(calc_amount).replace(',', ''))
                if numeric_match:
                    try:
                        return float(numeric_match.group().replace(',', ''))
                    except ValueError:
                        pass
        
        return None
    
    def _extract_reasoning_chain(self, reasoning_result: Dict[str, Any]) -> List[str]:
        """Extract reasoning chain from reasoning result."""
        # Try reasoning_chain field
        chain = reasoning_result.get('reasoning_chain', [])
        if isinstance(chain, list) and chain:
            # Handle both string lists and dict lists
            if isinstance(chain[0], dict):
                return [f"{step.get('step', 'Step')}: {step.get('conclusion', step.get('analysis', ''))}" 
                       for step in chain]
            else:
                return [str(step) for step in chain]
        
        # Fallback: create basic reasoning chain
        decision = reasoning_result.get('decision', 'UNKNOWN')
        return [
            f"Policy analysis completed for the submitted claim",
            f"Eligibility and coverage requirements evaluated",
            f"Amount calculation performed based on policy terms",
            f"Final decision reached: {decision}"
        ]
    
    def _enhance_justification(self, justification: str) -> str:
        """Enhance justification text using LLM if available."""
        if not justification or len(justification) < 10:
            justification = "Decision made based on policy terms and claim analysis."
        
        # Use LLM to enhance justification if available
        if self.llm_client and len(justification) > 50:
            try:
                enhanced = self._enhance_text_with_llm(justification)
                if enhanced and len(enhanced) > len(justification):
                    return enhanced
            except Exception as e:
                logger.warning(f"Failed to enhance justification with LLM: {e}")
        
        return justification
    
    def _enhance_text_with_llm(self, text: str) -> str:
        """Enhance text clarity and readability using LLM."""
        try:
            prompt = f"""
Please enhance the following insurance decision justification text for clarity and professional presentation:

Original text: {text}

Requirements:
- Keep the same meaning and key facts
- Improve clarity and readability
- Use professional insurance terminology
- Ensure it's suitable for customer communication
- Keep it concise but comprehensive

Enhanced text:
            """
            
            response = self.llm_client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a professional insurance communications specialist."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=500
            )
            
            enhanced_text = response.choices[0].message.content.strip()
            return enhanced_text if enhanced_text else text
            
        except Exception as e:
            logger.error(f"Error enhancing text with LLM: {e}")
            return text
    
    def extract_supporting_clauses(self, contexts: List[Dict[str, Any]], 
                                 reasoning_result: Dict[str, Any]) -> List[SupportingClause]:
        """
        Extract supporting clauses from policy contexts.
        
        Args:
            contexts: Retrieved policy contexts
            reasoning_result: Reasoning pipeline output for relevance scoring
            
        Returns:
            List of SupportingClause objects
        """
        supporting_clauses = []
        
        try:
            for i, context in enumerate(contexts):
                chunk_id = context.get('chunk_id', f'clause_{i}')
                text = context.get('text', '')
                level = context.get('level', 'unknown')
                score = context.get('score', 0.5)
                
                if text and len(text) > 20:  # Only include substantial clauses
                    clause_type = self._determine_clause_type(text, level)
                    section = self._extract_section_info(context)
                    
                    supporting_clause = SupportingClause(
                        clause_id=chunk_id,
                        clause_text=text[:500] + "..." if len(text) > 500 else text,
                        relevance_score=min(score, 1.0),
                        clause_type=clause_type,
                        section=section
                    )
                    
                    supporting_clauses.append(supporting_clause)
            
            # Sort by relevance score
            supporting_clauses.sort(key=lambda x: x.relevance_score, reverse=True)
            
            # Limit to top 5 most relevant clauses
            return supporting_clauses[:5]
            
        except Exception as e:
            logger.error(f"Error extracting supporting clauses: {e}")
            return []
    
    def extract_exclusions(self, contexts: List[Dict[str, Any]], 
                          reasoning_result: Dict[str, Any]) -> List[ExclusionApplied]:
        """
        Extract applicable exclusions from policy contexts.
        
        Args:
            contexts: Retrieved policy contexts
            reasoning_result: Reasoning pipeline output
            
        Returns:
            List of ExclusionApplied objects
        """
        exclusions = []
        decision = reasoning_result.get('decision', '').upper()
        
        try:
            # Only look for exclusions if decision is rejected or partial
            if 'REJECTED' not in decision and 'PARTIAL' not in decision:
                return exclusions
            
            exclusion_keywords = [
                'exclusion', 'excluded', 'not covered', 'limitation', 
                'restriction', 'exception', 'waiting period'
            ]
            
            for i, context in enumerate(contexts):
                text = context.get('text', '').lower()
                
                # Check if context mentions exclusions
                if any(keyword in text for keyword in exclusion_keywords):
                    chunk_id = context.get('chunk_id', f'exclusion_{i}')
                    
                    # Determine impact based on decision
                    impact = "full_denial" if 'REJECTED' in decision else "partial_reduction"
                    
                    # Generate reason based on context
                    reason = self._generate_exclusion_reason(context.get('text', ''), reasoning_result)
                    
                    exclusion = ExclusionApplied(
                        exclusion_id=chunk_id,
                        exclusion_text=context.get('text', '')[:300] + "..." if len(context.get('text', '')) > 300 else context.get('text', ''),
                        reason_applied=reason,
                        impact=impact
                    )
                    
                    exclusions.append(exclusion)
            
            return exclusions[:3]  # Limit to top 3 exclusions
            
        except Exception as e:
            logger.error(f"Error extracting exclusions: {e}")
            return []
    
    def _determine_clause_type(self, text: str, level: str) -> str:
        """Determine the type of policy clause."""
        text_lower = text.lower()
        
        if any(word in text_lower for word in ['covered', 'benefits', 'eligible']):
            return 'coverage'
        elif any(word in text_lower for word in ['excluded', 'limitation', 'restriction']):
            return 'exclusion'
        elif any(word in text_lower for word in ['condition', 'requirement', 'must', 'shall']):
            return 'condition'
        elif level == 'policy':
            return 'general'
        else:
            return 'provision'
    
    def _extract_section_info(self, context: Dict[str, Any]) -> Optional[str]:
        """Extract section information from context."""
        # Try to extract section from metadata
        metadata = context.get('metadata', {})
        section = metadata.get('section_name') or metadata.get('section')
        
        if section:
            return section
        
        # Try to extract from text
        text = context.get('text', '')
        section_match = re.search(r'SECTION\s+([A-Z])\)', text)
        if section_match:
            return f"Section {section_match.group(1)}"
        
        # Use level as fallback
        return context.get('level', '').title()
    
    def _generate_exclusion_reason(self, exclusion_text: str, reasoning_result: Dict[str, Any]) -> str:
        """Generate reason why an exclusion applies."""
        # Simple rule-based reason generation
        text_lower = exclusion_text.lower()
        
        if 'waiting period' in text_lower:
            return "Policy waiting period has not been satisfied"
        elif 'pre-existing' in text_lower:
            return "Condition classified as pre-existing"
        elif 'age' in text_lower:
            return "Age-related exclusion applies"
        elif 'excluded' in text_lower:
            return "Procedure/condition is specifically excluded from coverage"
        else:
            return "Policy exclusion clause applies to this claim"
    
    def _generate_recommendations(self, reasoning_result: Dict[str, Any], decision: DecisionType) -> List[str]:
        """Generate actionable recommendations based on decision."""
        recommendations = []
        
        if decision == DecisionType.APPROVED:
            recommendations.extend([
                "Proceed with claim processing and documentation",
                "Ensure all required medical reports are submitted",
                "Coordinate with healthcare provider for direct billing if applicable"
            ])
        elif decision == DecisionType.REJECTED:
            recommendations.extend([
                "Review policy terms and coverage details",
                "Consider appealing the decision with additional documentation",
                "Consult with your insurance agent for clarification"
            ])
        elif decision == DecisionType.PARTIAL:
            recommendations.extend([
                "Review the partial coverage amount and rationale",
                "Submit additional documentation if available",
                "Consider supplementary insurance for better coverage"
            ])
        else:  # REQUIRES_REVIEW
            recommendations.extend([
                "Provide additional information as requested",
                "Schedule consultation with claims specialist",
                "Ensure all documentation is complete and accurate"
            ])
        
        # Add any recommendations from reasoning result
        existing_recommendations = reasoning_result.get('recommendations', [])
        if existing_recommendations:
            recommendations.extend(existing_recommendations)
        
        return list(set(recommendations))  # Remove duplicates
    
    def _generate_next_steps(self, reasoning_result: Dict[str, Any], decision: DecisionType) -> List[str]:
        """Generate required next steps based on decision."""
        next_steps = []
        
        if decision == DecisionType.APPROVED:
            next_steps.extend([
                "Claim will be processed within 7-10 business days",
                "Payment will be made via registered bank account",
                "Claim settlement letter will be issued"
            ])
        elif decision == DecisionType.REJECTED:
            next_steps.extend([
                "Formal rejection letter will be issued within 3 business days",
                "Appeal process information will be provided",
                "No further action required unless appealing"
            ])
        elif decision == DecisionType.PARTIAL:
            next_steps.extend([
                "Partial payment will be processed within 7 business days",
                "Detailed breakdown of coverage will be provided",
                "Option to appeal for additional coverage available"
            ])
        else:  # REQUIRES_REVIEW
            next_steps.extend([
                "Additional review will be conducted within 5 business days",
                "You may be contacted for additional information",
                "Status updates will be provided via registered communication"
            ])
        
        return next_steps
    
    def _prepare_metadata(self, reasoning_result: Dict[str, Any]) -> Dict[str, Any]:
        """Prepare comprehensive metadata for the response."""
        metadata = reasoning_result.get('metadata', {}).copy()
        
        # Add processing metadata
        metadata.update({
            'structured_response_generated_at': datetime.now().isoformat(),
            'processing_pipeline_version': '1.0',
            'validation_system_version': '1.0',
            'original_confidence': reasoning_result.get('confidence_score'),
            'reasoning_steps_count': len(reasoning_result.get('reasoning_chain', [])),
            'contexts_analyzed': len(reasoning_result.get('contexts', []))
        })
        
        return metadata
    
    def _store_structured_response(self, response: PolicyDecisionResponse) -> None:
        """Store structured response to file."""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"structured_response_{timestamp}.json"
            filepath = self.storage_dir / filename
            
            # Convert to JSON-serializable format
            response_dict = response.dict()
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(response_dict, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Structured response stored to: {filepath}")
            
        except Exception as e:
            logger.error(f"Error storing structured response: {e}")


class DecisionValidator:
    """
    Comprehensive decision validation system for policy compliance and quality assurance.
    
    Performs multiple validation checks to ensure decisions meet policy requirements,
    regulatory standards, and logical consistency.
    """
    
    def __init__(self):
        """Initialize the Decision Validator."""
        # IRDAI and regulatory guidelines
        self.regulatory_guidelines = {
            'max_claim_processing_days': 30,
            'min_documentation_requirements': ['claim_form', 'medical_reports'],
            'mandatory_exclusions': ['war', 'nuclear_risks', 'intentional_self_harm'],
            'age_limits': {'min': 18, 'max': 80},
            'waiting_periods': {'general': 30, 'pre_existing': 365}
        }
        
        logger.info("Decision Validator initialized")
    
    def validate_decision(self, decision_response: PolicyDecisionResponse, 
                         original_query: str, contexts: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Perform comprehensive validation of the policy decision response.
        
        Args:
            decision_response: PolicyDecisionResponse instance to validate
            original_query: Original user query for context
            contexts: Retrieved policy contexts used in decision making
            
        Returns:
            Dictionary containing:
            - is_valid: bool - Overall validation result
            - validation_details: dict - Individual check results
            - confidence_adjustment: float - Confidence score adjustment
            - validation_issues: list - List of identified issues
            - recommendations: list - Validation recommendations
        """
        try:
            logger.info("Starting comprehensive decision validation")
            
            # Perform individual validation checks
            validation_checks = {
                'policy_compliance': self.check_policy_compliance(decision_response, contexts),
                'regulatory_compliance': self.check_regulatory_compliance(decision_response),
                'logical_consistency': self.check_logical_consistency(decision_response),
                'amount_accuracy': self.validate_amount_calculation(decision_response, contexts),
                'clause_mapping': self.validate_clause_mapping(decision_response, contexts)
            }
            
            # Calculate overall validity
            is_valid = all(validation_checks.values())
            
            # Calculate confidence adjustment
            confidence_adjustment = self.calculate_confidence_adjustment(validation_checks)
            
            # Collect validation issues
            validation_issues = self._collect_validation_issues(validation_checks)
            
            # Generate validation recommendations
            recommendations = self._generate_validation_recommendations(validation_checks, decision_response)
            
            validation_result = {
                'is_valid': is_valid,
                'validation_details': validation_checks,
                'confidence_adjustment': confidence_adjustment,
                'validation_issues': validation_issues,
                'recommendations': recommendations,
                'validation_timestamp': datetime.now().isoformat()
            }
            
            logger.info(f"Decision validation completed: {'VALID' if is_valid else 'INVALID'}")
            return validation_result
            
        except Exception as e:
            logger.error(f"Error in decision validation: {e}")
            return {
                'is_valid': False,
                'validation_details': {},
                'confidence_adjustment': -0.5,
                'validation_issues': [f"Validation error: {str(e)}"],
                'recommendations': ["Manual review required due to validation error"]
            }
    
    def check_policy_compliance(self, decision_response: PolicyDecisionResponse, 
                              contexts: List[Dict[str, Any]]) -> bool:
        """
        Check if the decision complies with policy terms and conditions.
        
        Args:
            decision_response: Decision response to validate
            contexts: Policy contexts for compliance checking
            
        Returns:
            bool: True if policy compliant, False otherwise
        """
        try:
            # Check if supporting clauses are present for approved decisions
            if decision_response.decision == DecisionType.APPROVED:
                if not decision_response.supporting_clauses:
                    logger.warning("Approved decision lacks supporting clauses")
                    return False
            
            # Check if exclusions are properly applied for rejected decisions
            if decision_response.decision == DecisionType.REJECTED:
                # Should have either exclusions or clear justification
                if not decision_response.exclusions_applied and len(decision_response.justification) < 50:
                    logger.warning("Rejected decision lacks proper justification or exclusions")
                    return False
            
            # Validate clause relevance scores
            for clause in decision_response.supporting_clauses:
                if clause.relevance_score < 0.3:
                    logger.warning(f"Low relevance clause included: {clause.clause_id}")
                    return False
            
            # Check for mandatory policy elements
            justification_lower = decision_response.justification.lower()
            if decision_response.decision == DecisionType.APPROVED:
                if not any(word in justification_lower for word in ['covered', 'eligible', 'benefits']):
                    logger.warning("Approved decision lacks coverage confirmation")
                    return False
            
            return True
            
        except Exception as e:
            logger.error(f"Error in policy compliance check: {e}")
            return False
    
    def check_regulatory_compliance(self, decision_response: PolicyDecisionResponse) -> bool:
        """
        Check compliance with insurance regulatory requirements (IRDAI guidelines).
        
        Args:
            decision_response: Decision response to validate
            
        Returns:
            bool: True if regulatory compliant, False otherwise
        """
        try:
            # Check if mandatory fields are present
            required_fields = ['decision', 'justification', 'reasoning_chain']
            for field in required_fields:
                if not getattr(decision_response, field):
                    logger.warning(f"Missing required field for regulatory compliance: {field}")
                    return False
            
            # Check justification length (regulatory requirement for detailed reasoning)
            if len(decision_response.justification) < 100:
                logger.warning("Justification too brief for regulatory compliance")
                return False
            
            # Check reasoning chain completeness
            if len(decision_response.reasoning_chain) < 3:
                logger.warning("Insufficient reasoning steps for regulatory compliance")
                return False
            
            # Validate amount reasonableness for approved claims
            if decision_response.decision == DecisionType.APPROVED and decision_response.amount:
                if decision_response.amount > 10000000:  # 1 crore limit check
                    logger.warning("Amount exceeds typical regulatory limits")
                    return False
            
            # Check for required next steps
            if not decision_response.next_steps:
                logger.warning("Missing required next steps for regulatory compliance")
                return False
            
            return True
            
        except Exception as e:
            logger.error(f"Error in regulatory compliance check: {e}")
            return False
    
    def check_logical_consistency(self, decision_response: PolicyDecisionResponse) -> bool:
        """
        Check logical consistency across all parts of the decision.
        
        Args:
            decision_response: Decision response to validate
            
        Returns:
            bool: True if logically consistent, False otherwise
        """
        try:
            # Check decision-amount consistency
            if decision_response.decision == DecisionType.APPROVED:
                if decision_response.amount is None or decision_response.amount <= 0:
                    logger.warning("Approved decision has no valid amount")
                    return False
            elif decision_response.decision == DecisionType.REJECTED:
                if decision_response.amount is not None and decision_response.amount > 0:
                    logger.warning("Rejected decision has positive amount")
                    return False
            
            # Check justification-decision consistency
            justification_lower = decision_response.justification.lower()
            decision_str = decision_response.decision.value.lower()
            
            if 'approved' in justification_lower and decision_str != 'approved':
                logger.warning("Justification-decision mismatch: justification suggests approval")
                return False
            elif 'rejected' in justification_lower and decision_str != 'rejected':
                logger.warning("Justification-decision mismatch: justification suggests rejection")
                return False
            
            # Check exclusions consistency
            if decision_response.exclusions_applied:
                if decision_response.decision == DecisionType.APPROVED:
                    # Approved decisions shouldn't have full denial exclusions
                    for exclusion in decision_response.exclusions_applied:
                        if exclusion.impact == 'full_denial':
                            logger.warning("Approved decision has full denial exclusion")
                            return False
            
            # Check confidence score reasonableness
            if decision_response.confidence_score < 0.3 and decision_response.decision == DecisionType.APPROVED:
                logger.warning("Low confidence for approved decision")
                return False
            
            return True
            
        except Exception as e:
            logger.error(f"Error in logical consistency check: {e}")
            return False
    
    def validate_amount_calculation(self, decision_response: PolicyDecisionResponse, 
                                  contexts: List[Dict[str, Any]]) -> bool:
        """
        Validate the accuracy of amount calculations.
        
        Args:
            decision_response: Decision response to validate
            contexts: Policy contexts for amount validation
            
        Returns:
            bool: True if amount calculation is valid, False otherwise
        """
        try:
            # Skip validation if no amount
            if decision_response.amount is None:
                return True
            
            amount = decision_response.amount
            
            # Basic reasonableness checks
            if amount < 0:
                logger.warning("Negative amount in decision")
                return False
            
            if amount > 50000000:  # 5 crore upper bound check
                logger.warning("Amount exceeds reasonable upper bound")
                return False
            
            # Check amount against context clues
            amount_mentioned_in_contexts = False
            for context in contexts:
                text = context.get('text', '')
                # Look for amount mentions in policy contexts
                if re.search(r'₹[\d,]+|\$[\d,]+|\d+\s*(?:lakh|crore|rupees)', text):
                    amount_mentioned_in_contexts = True
                    break
            
            # If amount is very high but no amounts mentioned in contexts, flag as suspicious
            if amount > 1000000 and not amount_mentioned_in_contexts:
                logger.warning("High amount without supporting context")
                return False
            
            # Check currency consistency
            if decision_response.currency not in ['INR', 'USD', 'EUR']:
                logger.warning(f"Unusual currency: {decision_response.currency}")
                return False
            
            return True
            
        except Exception as e:
            logger.error(f"Error in amount calculation validation: {e}")
            return False
    
    def validate_clause_mapping(self, decision_response: PolicyDecisionResponse, 
                              contexts: List[Dict[str, Any]]) -> bool:
        """
        Validate that the decision is properly mapped to supporting policy clauses.
        
        Args:
            decision_response: Decision response to validate
            contexts: Policy contexts for mapping validation
            
        Returns:
            bool: True if clause mapping is valid, False otherwise
        """
        try:
            # Check if supporting clauses exist for significant decisions
            if decision_response.decision in [DecisionType.APPROVED, DecisionType.REJECTED]:
                if not decision_response.supporting_clauses:
                    logger.warning("Major decision lacks supporting clauses")
                    return False
            
            # Validate clause IDs match context IDs
            context_ids = {ctx.get('chunk_id', '') for ctx in contexts}
            for clause in decision_response.supporting_clauses:
                if clause.clause_id not in context_ids:
                    logger.warning(f"Supporting clause ID not found in contexts: {clause.clause_id}")
                    return False
            
            # Check relevance scores are reasonable
            for clause in decision_response.supporting_clauses:
                if clause.relevance_score > 1.0 or clause.relevance_score < 0.0:
                    logger.warning(f"Invalid relevance score: {clause.relevance_score}")
                    return False
            
            # Validate clause types are appropriate
            valid_clause_types = ['coverage', 'exclusion', 'condition', 'general', 'provision']
            for clause in decision_response.supporting_clauses:
                if clause.clause_type not in valid_clause_types:
                    logger.warning(f"Invalid clause type: {clause.clause_type}")
                    return False
            
            # Check that exclusion clauses are properly mapped to exclusions_applied
            exclusion_clauses = [c for c in decision_response.supporting_clauses if c.clause_type == 'exclusion']
            if exclusion_clauses and not decision_response.exclusions_applied:
                logger.warning("Exclusion clauses present but no exclusions applied")
                return False
            
            return True
            
        except Exception as e:
            logger.error(f"Error in clause mapping validation: {e}")
            return False
    
    def calculate_confidence_adjustment(self, validation_checks: Dict[str, bool]) -> float:
        """
        Calculate confidence score adjustment based on validation results.
        
        Args:
            validation_checks: Dictionary of validation check results
            
        Returns:
            float: Confidence adjustment factor (-1.0 to 0.2)
        """
        try:
            # Weight different validation checks
            check_weights = {
                'policy_compliance': 0.3,
                'regulatory_compliance': 0.25,
                'logical_consistency': 0.25,
                'amount_accuracy': 0.1,
                'clause_mapping': 0.1
            }
            
            total_weight = sum(check_weights.values())
            weighted_score = 0.0
            
            for check_name, passed in validation_checks.items():
                weight = check_weights.get(check_name, 0.1)
                weighted_score += weight if passed else 0
            
            # Calculate adjustment factor
            success_rate = weighted_score / total_weight
            
            if success_rate >= 1.0:
                return 0.1  # Slight boost for perfect validation
            elif success_rate >= 0.8:
                return 0.0  # No adjustment for mostly valid
            elif success_rate >= 0.6:
                return -0.2  # Moderate penalty
            elif success_rate >= 0.4:
                return -0.4  # Significant penalty
            else:
                return -0.6  # Major penalty for poor validation
                
        except Exception as e:
            logger.error(f"Error calculating confidence adjustment: {e}")
            return -0.3  # Default penalty for calculation error
    
    def _collect_validation_issues(self, validation_checks: Dict[str, bool]) -> List[str]:
        """Collect specific validation issues for reporting."""
        issues = []
        
        for check_name, passed in validation_checks.items():
            if not passed:
                issue_messages = {
                    'policy_compliance': "Decision does not comply with policy terms and conditions",
                    'regulatory_compliance': "Decision does not meet regulatory requirements (IRDAI guidelines)",
                    'logical_consistency': "Decision contains logical inconsistencies",
                    'amount_accuracy': "Amount calculation appears inaccurate or unreasonable",
                    'clause_mapping': "Decision is not properly mapped to supporting policy clauses"
                }
                
                issues.append(issue_messages.get(check_name, f"Validation failed for {check_name}"))
        
        return issues
    
    def _generate_validation_recommendations(self, validation_checks: Dict[str, bool], 
                                          decision_response: PolicyDecisionResponse) -> List[str]:
        """Generate recommendations based on validation results."""
        recommendations = []
        
        if not validation_checks.get('policy_compliance', True):
            recommendations.append("Review policy terms and ensure decision aligns with coverage provisions")
        
        if not validation_checks.get('regulatory_compliance', True):
            recommendations.append("Enhance justification and ensure all regulatory requirements are met")
        
        if not validation_checks.get('logical_consistency', True):
            recommendations.append("Review decision for logical consistency across all components")
        
        if not validation_checks.get('amount_accuracy', True):
            recommendations.append("Verify amount calculation against policy terms and coverage limits")
        
        if not validation_checks.get('clause_mapping', True):
            recommendations.append("Improve mapping between decision and supporting policy clauses")
        
        # Add general recommendations based on decision type
        if decision_response.decision == DecisionType.REQUIRES_REVIEW:
            recommendations.append("Consider manual review by senior claims specialist")
        
        if decision_response.confidence_score < 0.7:
            recommendations.append("Low confidence score indicates need for additional review")
        
        return recommendations


def process_final_decision(reasoning_result: Dict[str, Any], contexts: List[Dict[str, Any]], 
                          original_query: str) -> Dict[str, Any]:
    """
    Coordinating function that processes reasoning pipeline output into final structured decision.
    
    Args:
        reasoning_result: Output from the reasoning pipeline (Step 4)
        contexts: Retrieved policy contexts
        original_query: Original user query
        
    Returns:
        Dictionary containing:
        - structured_response: PolicyDecisionResponse object
        - validation_result: Validation results
        - final_confidence: Adjusted confidence score
        - processing_metadata: Processing information
    """
    start_time = datetime.now()
    
    try:
        logger.info("Processing final structured decision")
        
        # Initialize systems
        validation_system = PolicyValidationSystem()
        validator = DecisionValidator()
        
        # Generate structured response
        structured_response = validation_system.generate_structured_response(
            reasoning_result, contexts
        )
        
        # Validate the decision
        validation_result = validator.validate_decision(
            structured_response, original_query, contexts
        )
        
        # Adjust confidence based on validation
        original_confidence = structured_response.confidence_score
        confidence_adjustment = validation_result.get('confidence_adjustment', 0.0)
        final_confidence = max(0.0, min(1.0, original_confidence + confidence_adjustment))
        
        # Update structured response with adjusted confidence
        structured_response.confidence_score = final_confidence
        
        processing_time = (datetime.now() - start_time).total_seconds()
        
        final_result = {
            'structured_response': structured_response.dict(),
            'validation_result': validation_result,
            'final_confidence': final_confidence,
            'confidence_adjustment': confidence_adjustment,
            'processing_metadata': {
                'processing_time_seconds': processing_time,
                'original_confidence': original_confidence,
                'validation_passed': validation_result.get('is_valid', False),
                'timestamp': datetime.now().isoformat(),
                'pipeline_stage': 'final_structured_output'
            }
        }
        
        logger.info(f"Final decision processing completed in {processing_time:.3f}s")
        return final_result
        
    except Exception as e:
        logger.error(f"Error in final decision processing: {e}")
        return {
            'error': str(e),
            'processing_metadata': {
                'processing_time_seconds': (datetime.now() - start_time).total_seconds(),
                'timestamp': datetime.now().isoformat(),
                'pipeline_stage': 'final_structured_output',
                'success': False
            }
        }


def main():
    """
    Example usage of the Structured Output Generation & Decision Validation Pipeline.
    """
    print("Structured Output Generation & Decision Validation Pipeline")
    print("=" * 80)
    
    try:
        # Sample reasoning result from Step 4
        sample_reasoning_result = {
            'decision': 'APPROVED',
            'confidence_score': 0.85,
            'calculated_amount': '₹500,000',
            'justification': 'The claim for knee surgery is approved based on policy coverage analysis. The procedure is covered under the comprehensive health plan with 80% coverage rate. Eligibility requirements are met and the calculated amount is within policy limits.',
            'reasoning_chain': [
                {'step': 'Policy Coverage Analysis', 'conclusion': 'COVERED at 80% rate', 'confidence': 0.9},
                {'step': 'Eligibility Assessment', 'conclusion': 'ELIGIBLE', 'confidence': 0.9},
                {'step': 'Amount Calculation', 'conclusion': 'CALCULATED AMOUNT: ₹500,000', 'confidence': 0.8},
                {'step': 'Final Decision', 'conclusion': 'APPROVED', 'confidence': 0.9}
            ],
            'metadata': {'processing_time': 1.5, 'models_used': ['reasoning_llm', 'validation_llm']}
        }
        
        # Sample contexts
        sample_contexts = [
            {
                'chunk_id': 'policy_xyz01',
                'text': 'Surgical procedures including knee surgery are covered under the comprehensive health plan at 80% of the eligible expenses.',
                'level': 'policy',
                'score': 0.9
            },
            {
                'chunk_id': 'clause_eligibility',
                'text': 'Coverage is available for policyholders aged 18-80 years with active policy status.',
                'level': 'clause',
                'score': 0.8
            }
        ]
        
        sample_query = "46M, knee surgery, Pune, 3-month policy"
        
        print(f"Sample Input:")
        print(f"Query: {sample_query}")
        print(f"Decision: {sample_reasoning_result['decision']}")
        print(f"Original Confidence: {sample_reasoning_result['confidence_score']}")
        print("-" * 60)
        
        # Process final decision
        final_result = process_final_decision(
            sample_reasoning_result, sample_contexts, sample_query
        )
        
        if 'error' in final_result:
            print(f"❌ Error: {final_result['error']}")
            return
        
        # Display results
        structured_response = final_result['structured_response']
        validation_result = final_result['validation_result']
        
        print(f"FINAL STRUCTURED DECISION:")
        print(f"Decision: {structured_response['decision']}")
        print(f"Final Confidence: {final_result['final_confidence']:.3f}")
        print(f"Amount: ₹{structured_response['amount']:,}" if structured_response['amount'] else "Amount: N/A")
        
        print(f"\nValidation Results:")
        print(f"Overall Valid: {'✅ YES' if validation_result['is_valid'] else '❌ NO'}")
        
        validation_details = validation_result.get('validation_details', {})
        for check_name, passed in validation_details.items():
            status = "✅ PASS" if passed else "❌ FAIL"
            print(f"  {check_name.replace('_', ' ').title()}: {status}")
        
        print(f"\nSupporting Clauses: {len(structured_response['supporting_clauses'])}")
        for clause in structured_response['supporting_clauses']:
            print(f"  - {clause['clause_id']}: {clause['clause_type']} (score: {clause['relevance_score']:.2f})")
        
        print(f"\nRecommendations: {len(structured_response['recommendations'])}")
        for rec in structured_response['recommendations'][:3]:
            print(f"  - {rec}")
        
        print(f"\nNext Steps: {len(structured_response['next_steps'])}")
        for step in structured_response['next_steps'][:3]:
            print(f"  - {step}")
        
        processing_time = final_result['processing_metadata']['processing_time_seconds']
        print(f"\nProcessing Time: {processing_time:.3f}s")
        
        print(f"\n✅ Structured output generation and validation completed successfully!")
        
    except Exception as e:
        logger.error(f"Example execution failed: {e}")
        print(f"❌ Error: {e}")


if __name__ == "__main__":
    main()