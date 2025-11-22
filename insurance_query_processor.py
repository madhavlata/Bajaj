"""
Insurance Query Processor

This module handles structured information extraction from natural language queries
using OpenAI's LLM API. It parses user inputs to extract demographic, medical,
geographic, and policy-related information for insurance claim processing.

Author: AI Assistant
Date: 2025
"""

import os
import json
import logging
import re
from typing import Dict, Any, Optional, List
from datetime import datetime, timedelta
from dataclasses import dataclass
from pathlib import Path

import openai
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ExtractedQuery:
    """Data class for extracted query information."""
    original_query: str
    demographic: Dict[str, Any]
    medical: Dict[str, Any]
    geographic: Dict[str, Any]
    policy: Dict[str, Any]
    semantic_query: str
    keyword_query: str
    extraction_timestamp: str


class InsuranceQueryProcessor:
    """
    Processes natural language insurance queries and extracts structured information
    using OpenAI's LLM API for accurate context-sensitive parsing.
    """
    
    def __init__(self, openai_api_key: Optional[str] = None, storage_dir: str = "query_extractions"):
        """
        Initialize the Insurance Query Processor.
        
        Args:
            openai_api_key: OpenAI API key (optional, will use env var if not provided)
            storage_dir: Directory to store extracted query information
        """
        self.api_key = openai_api_key or os.getenv('OPENAI_API_KEY')
        if not self.api_key:
            raise ValueError("OpenAI API key is required. Set OPENAI_API_KEY environment variable.")
        
        # Initialize OpenAI client with custom configuration to avoid proxy issues
        try:
            import httpx
            # Create a custom HTTP client without proxy settings
            http_client = httpx.Client(timeout=30.0)
            self.client = openai.OpenAI(api_key=self.api_key, http_client=http_client)
        except Exception as e:
            # Fallback to basic initialization
            logger.warning(f"Custom HTTP client failed, using basic initialization: {e}")
            self.client = openai.OpenAI(api_key=self.api_key)
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(exist_ok=True)
        
        # Predefined mappings for consistency
        self.procedure_types = {
            'surgery': ['surgery', 'operation', 'surgical', 'procedure'],
            'diagnostic': ['scan', 'mri', 'ct', 'x-ray', 'test', 'examination'],
            'treatment': ['therapy', 'treatment', 'medication', 'prescription'],
            'emergency': ['emergency', 'urgent', 'accident', 'trauma']
        }
        
        self.region_mappings = {
            'mumbai': 'MH-01', 'pune': 'MH-02', 'delhi': 'DL-01', 'bangalore': 'KA-01',
            'chennai': 'TN-01', 'hyderabad': 'TG-01', 'kolkata': 'WB-01', 'ahmedabad': 'GJ-01'
        }
        
        logger.info("Insurance Query Processor initialized")
    
    def parse_query(self, query: str) -> Dict[str, Any]:
        """
        Parse natural language query and extract structured information using OpenAI LLM.
        
        Args:
            query: Natural language query string
            
        Returns:
            Dictionary containing structured extracted information
        """
        try:
            logger.info(f"Processing query: {query[:100]}...")
            
            # Use OpenAI to extract structured information
            extraction_prompt = self._build_extraction_prompt(query)
            response = self.client.chat.completions.create(
                model="gpt-4",
                messages=[
                    {"role": "system", "content": self._get_system_prompt()},
                    {"role": "user", "content": extraction_prompt}
                ],
                temperature=0.1,
                max_tokens=1000
            )
            
            # Parse the LLM response
            llm_response = response.choices[0].message.content
            extracted_data = self._parse_llm_response(llm_response, query)
            
            # Enhance with rule-based extraction
            extracted_info = {
                'demographic': {
                    'age': extracted_data.get('age') or self.extract_age(query),
                    'gender': extracted_data.get('gender') or self.extract_gender(query)
                },
                'medical': {
                    'procedure': extracted_data.get('procedure') or self.extract_procedure(query),
                    'procedure_type': self.classify_procedure(
                        extracted_data.get('procedure') or self.extract_procedure(query)
                    )
                },
                'geographic': {
                    'location': extracted_data.get('location') or self.extract_location(query),
                    'region_code': self.get_region_code(
                        extracted_data.get('location') or self.extract_location(query)
                    )
                },
                'policy': {
                    'duration': extracted_data.get('policy_duration') or self.extract_policy_duration(query),
                    'policy_status': self.determine_policy_status(
                        extracted_data.get('policy_duration') or self.extract_policy_duration(query)
                    )
                },
                'semantic_query': self._generate_semantic_query(extracted_data, query),
                'keyword_query': self._generate_keyword_query(extracted_data, query)
            }
            
            # Store the extracted information
            extracted_query = ExtractedQuery(
                original_query=query,
                demographic=extracted_info['demographic'],
                medical=extracted_info['medical'],
                geographic=extracted_info['geographic'],
                policy=extracted_info['policy'],
                semantic_query=extracted_info['semantic_query'],
                keyword_query=extracted_info['keyword_query'],
                extraction_timestamp=datetime.now().isoformat()
            )
            
            self._store_extracted_query(extracted_query)
            
            logger.info("Query processing completed successfully")
            return extracted_info
            
        except Exception as e:
            logger.error(f"Error processing query: {e}")
            raise
    
    def _get_system_prompt(self) -> str:
        """Get the system prompt for LLM extraction."""
        return """You are an expert insurance claim processor. Extract structured information from natural language queries about insurance claims. 

        Extract the following information and respond in JSON format:
        - age: integer (person's age)
        - gender: string (male/female/other)
        - procedure: string (medical procedure or condition)
        - location: string (city or location)
        - policy_duration: string (how long the policy has been active)
        
        If information is not available, use null. Be precise and conservative in extraction."""
    
    def _build_extraction_prompt(self, query: str) -> str:
        """Build the extraction prompt for the LLM."""
        return f"""Extract structured information from this insurance query:

        Query: "{query}"
        
        Extract and return JSON with these fields:
        {{
            "age": <integer or null>,
            "gender": <string or null>,
            "procedure": <string or null>,
            "location": <string or null>,
            "policy_duration": <string or null>
        }}"""
    
    def _parse_llm_response(self, response: str, original_query: str) -> Dict[str, Any]:
        """Parse the LLM response and extract JSON data."""
        try:
            # Try to extract JSON from the response
            json_start = response.find('{')
            json_end = response.rfind('}') + 1
            
            if json_start != -1 and json_end > json_start:
                json_str = response[json_start:json_end]
                return json.loads(json_str)
            else:
                logger.warning("No JSON found in LLM response, using fallback extraction")
                return {}
                
        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse LLM JSON response: {e}")
            return {}
    
    def extract_age(self, query: str) -> Optional[int]:
        """Extract age from query using regex patterns."""
        patterns = [
            r'(\d{1,3})\s*(?:year|yr|y)\s*old',
            r'(\d{1,3})\s*(?:year|yr|y)',
            r'age\s*:?\s*(\d{1,3})',
            r'(\d{1,3})M',  # 46M format
            r'(\d{1,3})F'   # 46F format
        ]
        
        for pattern in patterns:
            match = re.search(pattern, query, re.IGNORECASE)
            if match:
                age = int(match.group(1))
                if 0 <= age <= 120:  # Reasonable age range
                    return age
        
        return None
    
    def extract_gender(self, query: str) -> Optional[str]:
        """Extract gender from query."""
        query_lower = query.lower()
        
        # Direct gender mentions
        if any(word in query_lower for word in ['male', 'man', 'mr', 'gentleman']):
            return 'male'
        elif any(word in query_lower for word in ['female', 'woman', 'mrs', 'ms', 'lady']):
            return 'female'
        
        # Gender indicators in format like "46M" or "46F"
        if re.search(r'\d+M\b', query, re.IGNORECASE):
            return 'male'
        elif re.search(r'\d+F\b', query, re.IGNORECASE):
            return 'female'
        
        return None
    
    def extract_procedure(self, query: str) -> Optional[str]:
        """Extract medical procedure from query."""
        # Common medical procedures
        procedures = [
            'knee surgery', 'hip surgery', 'heart surgery', 'brain surgery',
            'cataract surgery', 'appendectomy', 'gallbladder surgery',
            'mri scan', 'ct scan', 'x-ray', 'ultrasound',
            'chemotherapy', 'radiotherapy', 'dialysis',
            'physiotherapy', 'consultation', 'check-up'
        ]
        
        query_lower = query.lower()
        for procedure in procedures:
            if procedure in query_lower:
                return procedure
        
        # Look for surgery-related terms
        surgery_match = re.search(r'(\w+)\s+surgery', query_lower)
        if surgery_match:
            return f"{surgery_match.group(1)} surgery"
        
        return None
    
    def classify_procedure(self, procedure: Optional[str]) -> Optional[str]:
        """Classify the medical procedure type."""
        if not procedure:
            return None
        
        procedure_lower = procedure.lower()
        
        for proc_type, keywords in self.procedure_types.items():
            if any(keyword in procedure_lower for keyword in keywords):
                return proc_type
        
        return 'other'
    
    def extract_location(self, query: str) -> Optional[str]:
        """Extract location from query."""
        # Common Indian cities
        cities = [
            'mumbai', 'pune', 'delhi', 'bangalore', 'chennai', 'hyderabad',
            'kolkata', 'ahmedabad', 'surat', 'jaipur', 'lucknow', 'kanpur',
            'nagpur', 'indore', 'thane', 'bhopal', 'visakhapatnam', 'pimpri'
        ]
        
        query_lower = query.lower()
        for city in cities:
            if city in query_lower:
                return city.title()
        
        # Look for "in <location>" pattern
        location_match = re.search(r'\bin\s+([A-Za-z]+)', query, re.IGNORECASE)
        if location_match:
            return location_match.group(1).title()
        
        return None
    
    def get_region_code(self, location: Optional[str]) -> Optional[str]:
        """Map location to region code."""
        if not location:
            return None
        
        location_lower = location.lower()
        return self.region_mappings.get(location_lower)
    
    def extract_policy_duration(self, query: str) -> Optional[str]:
        """Extract policy duration from query."""
        patterns = [
            r'(\d+)\s*(?:month|mo|m)\s*(?:old|policy)',
            r'(\d+)\s*(?:year|yr|y)\s*(?:old|policy)',
            r'(\d+)\s*(?:day|d)\s*(?:old|policy)',
            r'policy\s*(?:of|for)?\s*(\d+)\s*(?:month|year|day)',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, query, re.IGNORECASE)
            if match:
                duration = match.group(1)
                if 'month' in match.group(0).lower() or 'mo' in match.group(0).lower():
                    return f"{duration} months"
                elif 'year' in match.group(0).lower() or 'yr' in match.group(0).lower():
                    return f"{duration} years"
                elif 'day' in match.group(0).lower():
                    return f"{duration} days"
        
        return None
    
    def determine_policy_status(self, duration: Optional[str]) -> Optional[str]:
        """Determine policy status based on duration."""
        if not duration:
            return None
        
        # Extract numeric value and unit
        match = re.search(r'(\d+)\s*(month|year|day)', duration.lower())
        if not match:
            return None
        
        value = int(match.group(1))
        unit = match.group(2)
        
        # Determine status based on typical policy terms
        if unit == 'day':
            return 'very_new' if value < 30 else 'new'
        elif unit == 'month':
            if value < 3:
                return 'new'
            elif value < 12:
                return 'active'
            else:
                return 'mature'
        elif unit == 'year':
            if value < 1:
                return 'active'
            else:
                return 'mature'
        
        return 'active'
    
    def _generate_semantic_query(self, extracted_data: Dict[str, Any], original_query: str) -> str:
        """Generate semantic query for dense retrieval."""
        components = []
        
        # Add medical information
        if extracted_data.get('procedure'):
            components.append(f"medical procedure {extracted_data['procedure']}")
        
        # Add demographic info
        age = extracted_data.get('age')
        gender = extracted_data.get('gender')
        if age and gender:
            components.append(f"{age} year old {gender}")
        elif age:
            components.append(f"{age} years old")
        elif gender:
            components.append(gender)
        
        # Add location context
        if extracted_data.get('location'):
            components.append(f"treatment in {extracted_data['location']}")
        
        # Add policy context
        if extracted_data.get('policy_duration'):
            components.append(f"insurance policy {extracted_data['policy_duration']}")
        
        if components:
            return "Insurance claim for " + ", ".join(components)
        else:
            return original_query
    
    def _generate_keyword_query(self, extracted_data: Dict[str, Any], original_query: str) -> str:
        """Generate keyword query for sparse retrieval."""
        keywords = []
        
        # Extract key terms
        if extracted_data.get('procedure'):
            keywords.extend(extracted_data['procedure'].split())
        
        if extracted_data.get('location'):
            keywords.append(extracted_data['location'])
        
        if extracted_data.get('gender'):
            keywords.append(extracted_data['gender'])
        
        # Add original query words (filtered)
        stop_words = {'a', 'an', 'the', 'in', 'on', 'at', 'for', 'with', 'by', 'is', 'are', 'was', 'were'}
        original_words = [word.lower() for word in original_query.split() 
                         if word.lower() not in stop_words and len(word) > 2]
        keywords.extend(original_words)
        
        return " ".join(set(keywords))  # Remove duplicates
    
    def _store_extracted_query(self, extracted_query: ExtractedQuery) -> None:
        """Store extracted query information to JSON file."""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"query_extraction_{timestamp}.json"
            filepath = self.storage_dir / filename
            
            # Convert to dictionary for JSON serialization
            data = {
                'original_query': extracted_query.original_query,
                'demographic': extracted_query.demographic,
                'medical': extracted_query.medical,
                'geographic': extracted_query.geographic,
                'policy': extracted_query.policy,
                'semantic_query': extracted_query.semantic_query,
                'keyword_query': extracted_query.keyword_query,
                'extraction_timestamp': extracted_query.extraction_timestamp
            }
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Extracted query stored to: {filepath}")
            
        except Exception as e:
            logger.error(f"Error storing extracted query: {e}")
    
    def load_extracted_queries(self) -> List[Dict[str, Any]]:
        """Load all previously extracted queries."""
        extracted_queries = []
        
        try:
            for filepath in self.storage_dir.glob("query_extraction_*.json"):
                with open(filepath, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    extracted_queries.append(data)
            
            logger.info(f"Loaded {len(extracted_queries)} extracted queries")
            return extracted_queries
            
        except Exception as e:
            logger.error(f"Error loading extracted queries: {e}")
            return []


def main():
    """
    Example usage of the Insurance Query Processor.
    """
    print("Insurance Query Processor - Example Usage")
    print("=" * 60)
    
    try:
        # Initialize processor
        processor = InsuranceQueryProcessor()
        
        # Test queries
        test_queries = [
            "46M, knee surgery, Pune, 3-month policy",
            "32 year old female, MRI scan in Mumbai, 1 year old insurance policy",
            "Emergency appendectomy for 28 year old man in Delhi, 6 month policy",
            "Cataract surgery, 65 year old woman, Bangalore, 2 year old policy"
        ]
        
        for i, query in enumerate(test_queries, 1):
            print(f"\nTest Query {i}: {query}")
            print("-" * 40)
            
            # Process query
            result = processor.parse_query(query)
            
            # Display results
            print("Extracted Information:")
            print(json.dumps(result, indent=2))
            
            print(f"Semantic Query: {result['semantic_query']}")
            print(f"Keyword Query: {result['keyword_query']}")
        
        # Show stored queries
        print(f"\nStored Queries: {len(processor.load_extracted_queries())}")
        
    except Exception as e:
        logger.error(f"Example execution failed: {e}")
        print(f"Error: {e}")


if __name__ == "__main__":
    main()