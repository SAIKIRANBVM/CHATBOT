"""Hybrid prompting system with Chain-of-Thought and Few-Shot examples."""
import logging
import re
from typing import Dict, List, Any, Optional, Tuple
from enum import Enum

logger = logging.getLogger(__name__)


class QuestionComplexity(Enum):
    """Question complexity levels."""
    SIMPLE = "simple"      # Direct factual questions
    MODERATE = "moderate"  # Questions requiring some analysis
    COMPLEX = "complex"    # Multi-step reasoning questions


class HybridPromptingSystem:
    """Advanced prompting system combining Chain-of-Thought and Few-Shot examples."""
    
    def __init__(self, domain: str = "default"):
        """Initialize the hybrid prompting system.
        
        Args:
            domain: Domain context (default, education, technical, etc.)
        """
        self.domain = domain
        self.complexity_indicators = self._load_complexity_indicators()
        self.few_shot_examples = self._load_few_shot_examples()
        self.cot_templates = self._load_cot_templates()
    
    def _load_complexity_indicators(self) -> Dict[str, List[str]]:
        """Load indicators for different complexity levels."""
        return {
            "simple": [
                # Direct factual queries
                "what is", "define", "who is", "when did", "where is",
                "how many", "list", "name", "meaning of",
                "what does", "which", "is there", "are there"
            ],
            "moderate": [
                # Analysis and comparison queries
                "compare", "difference between", "advantages", "disadvantages",
                "why does", "how does", "explain", "describe",
                "relationship between", "impact of", "effect of"
            ],
            "complex": [
                # Multi-step reasoning queries
                "analyze", "evaluate", "assess", "recommend", "strategy",
                "develop", "create", "design", "optimize", "solve",
                "multiple", "several", "various", "step by step",
                "process for", "approach to", "best way to",
                "considering", "taking into account", "given that"
            ]
        }
    
    def _load_few_shot_examples(self) -> Dict[str, List[Dict[str, str]]]:
        """Load few-shot examples for each complexity level."""
        return {
            "simple": [
                {
                    "query": "What is tier 1?",
                    "response": "Tier 1 refers to the first level of intervention in a multi-tiered support system. It typically involves universal, whole-school prevention strategies that apply to all students."
                },
                {
                    "query": "Who is the president?",
                    "response": "Based on the provided documents, [specific name/title from context]. [Additional relevant details if available in context]"
                },
                {
                    "query": "Define absence intervention plan",
                    "response": "An absence intervention plan is a structured approach designed to address chronic absenteeism through targeted interventions and support strategies."
                }
            ],
            "moderate": [
                {
                    "query": "How does tier 2 differ from tier 1?",
                    "response": "Tier 2 differs from Tier 1 in several key ways:\n\n• **Scope**: Tier 1 targets all students universally, while Tier 2 focuses on students showing early signs of risk\n• **Intensity**: Tier 2 provides more targeted, individualized support\n• **Intervention type**: Tier 1 uses prevention strategies, Tier 2 uses early intervention approaches\n• **Implementation**: Tier 1 is school-wide, Tier 2 is delivered to specific student groups"
                },
                {
                    "query": "Why is attendance important for student success?",
                    "response": "Attendance is crucial for student success because:\n\n• **Academic impact**: Regular attendance ensures students don't miss essential instruction\n• **Skill development**: Consistent participation builds learning momentum and retention\n• **Social connections**: Present students develop peer relationships and school engagement\n• **Long-term outcomes**: Good attendance patterns correlate with higher graduation rates and future success"
                }
            ],
            "complex": [
                {
                    "query": "Develop a comprehensive strategy to improve attendance for chronically absent students",
                    "thinking": "This requires analyzing multiple factors affecting attendance, considering various intervention levels, and creating a systematic approach. I need to think through:\n1. Root causes of chronic absenteeism\n2. Available intervention tiers\n3. Implementation strategies\n4. Monitoring and evaluation methods\n5. Stakeholder involvement",
                    "response": "**Comprehensive Attendance Improvement Strategy**\n\n**Phase 1: Assessment and Identification**\n• Analyze attendance data to identify patterns and root causes\n• Categorize students by absenteeism severity and contributing factors\n• Assess family and community barriers\n\n**Phase 2: Multi-Tiered Interventions**\n• **Tier 1**: School-wide culture improvements, clear attendance policies\n• **Tier 2**: Targeted support for at-risk students, mentoring programs\n• **Tier 3**: Intensive family engagement, case management\n• **Tier 4**: Comprehensive wraparound services, external agency coordination\n\n**Phase 3: Implementation and Monitoring**\n• Establish clear roles and responsibilities\n• Create data tracking systems\n• Regular progress reviews and strategy adjustments\n• Celebrate improvements and recognize success"
                }
            ]
        }
    
    def _load_cot_templates(self) -> Dict[str, str]:
        """Load Chain-of-Thought templates for complex reasoning."""
        return {
            "analysis": """Let me think through this step by step:

**Step 1: Understanding the Question**
{question_analysis}

**Step 2: Identifying Key Components**
{key_components}

**Step 3: Analyzing Relationships**
{relationships}

**Step 4: Drawing Conclusions**
{conclusions}

**Final Answer:**
{final_answer}""",
            
            "problem_solving": """I'll approach this systematically:

**1. Problem Definition**
{problem_definition}

**2. Available Information**
{available_info}

**3. Possible Solutions**
{possible_solutions}

**4. Evaluation Criteria**
{evaluation_criteria}

**5. Recommended Approach**
{recommended_approach}""",
            
            "comparison": """Let me compare these systematically:

**Aspect 1: {aspect_1}**
{comparison_1}

**Aspect 2: {aspect_2}**
{comparison_2}

**Aspect 3: {aspect_3}**
{comparison_3}

**Summary:**
{summary}"""
        }
    
    def detect_question_complexity(self, query: str) -> QuestionComplexity:
        """Detect the complexity level of a question.
        
        Args:
            query: The user's question
            
        Returns:
            QuestionComplexity enum value
        """
        query_lower = query.lower().strip()
        
        # Count words and sentence structures
        word_count = len(query_lower.split())
        sentence_count = len([s for s in re.split(r'[.!?]+', query) if s.strip()])
        
        # Check for complexity indicators
        complex_score = 0
        moderate_score = 0
        simple_score = 0
        
        # Score based on keywords
        for indicator in self.complexity_indicators["complex"]:
            if indicator in query_lower:
                complex_score += 2
        
        for indicator in self.complexity_indicators["moderate"]:
            if indicator in query_lower:
                moderate_score += 1
        
        for indicator in self.complexity_indicators["simple"]:
            if indicator in query_lower:
                simple_score += 1
        
        # Additional complexity factors
        if word_count > 15:
            complex_score += 1
        elif word_count > 8:
            moderate_score += 1
        else:
            simple_score += 1
        
        if sentence_count > 1:
            complex_score += 1
        
        # Check for question words suggesting complexity
        complex_patterns = [
            r'\b(how can|what should|best way|recommend|suggest)\b',
            r'\b(multiple|several|various|different)\b',
            r'\b(considering|given that|taking into account)\b',
            r'\b(analyze|evaluate|assess|compare)\b'
        ]
        
        for pattern in complex_patterns:
            if re.search(pattern, query_lower):
                complex_score += 2
        
        # Determine final complexity
        if complex_score >= moderate_score and complex_score >= simple_score:
            return QuestionComplexity.COMPLEX
        elif moderate_score >= simple_score:
            return QuestionComplexity.MODERATE
        else:
            return QuestionComplexity.SIMPLE
    
    def generate_prompt(
        self, 
        query: str, 
        context: str, 
        chat_history: List[Dict[str, str]] = None,
        domain_context: Optional[str] = None
    ) -> str:
        """Generate an appropriate prompt based on question complexity.
        
        Args:
            query: The user's question
            context: Document context
            chat_history: Previous conversation
            domain_context: Additional domain-specific context
            
        Returns:
            Formatted prompt string
        """
        complexity = self.detect_question_complexity(query)
        logger.info(f"Detected question complexity: {complexity.value} for query: '{query[:50]}...'")
        
        if complexity == QuestionComplexity.SIMPLE:
            return self._generate_simple_prompt(query, context, chat_history)
        elif complexity == QuestionComplexity.MODERATE:
            return self._generate_moderate_prompt(query, context, chat_history)
        else:
            return self._generate_complex_prompt(query, context, chat_history)
    
    def _generate_simple_prompt(
        self, 
        query: str, 
        context: str, 
        chat_history: List[Dict[str, str]] = None
    ) -> str:
        """Generate prompt for simple questions using few-shot examples."""
        
        # Select relevant few-shot examples
        examples = self._select_relevant_examples("simple", query)
        
        example_text = ""
        for example in examples[:2]:  # Use top 2 examples
            example_text += f"\nUser: {example['query']}\nAssistant: {example['response']}\n"
        
        return f"""You are a helpful AI assistant that provides clear, direct answers based on provided documents.

INSTRUCTIONS:
1. Answer questions accurately using ONLY information from the provided context
2. Keep answers concise and direct for simple factual questions
3. If information is not in the context, state "I don't have that information in the provided documents"
4. Be specific and cite relevant details from the context
5. Use your understanding to interpret context — understand the intent even if terms are misspelled, unclear, or phrased differently. 
   If needed, find the closest matching terms from the context and answer accordingly.

EXAMPLES:{example_text}

CONTEXT:
{context}

Now answer this question in a similar style:
User: {query}
Assistant:"""
    
    def _generate_moderate_prompt(
        self, 
        query: str, 
        context: str, 
        chat_history: List[Dict[str, str]] = None
    ) -> str:
        """Generate prompt for moderate questions with structured guidance."""
        
        examples = self._select_relevant_examples("moderate", query)
        
        example_text = ""
        for example in examples[:2]:
            example_text += f"\nUser: {example['query']}\nAssistant: {example['response']}\n"
        
        return f"""You are a helpful AI assistant that provides clear, structured answers for analytical questions.

INSTRUCTIONS:
1. Answer questions using ONLY information from the provided context
2. For analytical questions, organize your response with clear structure
3. Use bullet points or numbered lists when comparing or explaining multiple aspects
4. Provide specific details and explanations from the context
5. If information is incomplete, clearly state what's missing
6. Interpret unclear or misspelled terms by matching them to the closest terms in the context before answering.


RESPONSE FORMAT:
- Use clear headings when appropriate
- Structure comparisons with bullet points
- Explain relationships and connections
- Provide specific examples from context

EXAMPLES:{example_text}

CONTEXT:
{context}

Now answer this question with appropriate structure and analysis:
User: {query}
Assistant:"""
    
    def _generate_complex_prompt(
        self, 
        query: str, 
        context: str, 
        chat_history: List[Dict[str, str]] = None
    ) -> str:
        """Generate prompt for complex questions using Chain-of-Thought reasoning."""
        
        examples = self._select_relevant_examples("complex", query)
        
        # Build example with thinking process
        example_text = ""
        for example in examples[:1]:  # Use 1 detailed example
            if "thinking" in example:
                example_text += f"\nUser: {example['query']}\n"
                example_text += f"Assistant: Let me think through this systematically:\n\n**Thinking Process:**\n{example['thinking']}\n\n{example['response']}\n"
            else:
                example_text += f"\nUser: {example['query']}\nAssistant: {example['response']}\n"
        
        return f"""You are a helpful AI assistant that provides comprehensive, well-reasoned answers for complex questions.

INSTRUCTIONS:
1. For complex questions requiring analysis or planning, use Chain-of-Thought reasoning
2. Show your thinking process before providing the final answer
3. Break down complex problems into logical steps
4. Use ONLY information from the provided context
5. Structure your response clearly with headings and bullet points
6. If the question requires information not in the context, clearly state limitations
7. Interpret unclear, incomplete, or misspelled terms using the closest matches from the context before answering
8. IMPORTANT: Understand the intent even if wording is different or contains errors (e.g., "budjet" vs "budget").

RESPONSE FORMAT FOR COMPLEX QUESTIONS:
1. **Thinking Process**: Show your step-by-step reasoning
2. **Analysis**: Break down the key components
3. **Final Answer**: Provide structured, actionable response

EXAMPLE:{example_text}

CONTEXT:
{context}

Now answer this complex question using Chain-of-Thought reasoning:
User: {query}
Assistant: Let me think through this systematically:

**Thinking Process:**
[Show your reasoning steps here]

**Analysis:**
[Break down the key components]

**Final Answer:**"""
    
    def _select_relevant_examples(self, complexity: str, query: str) -> List[Dict[str, str]]:
        """Select the most relevant few-shot examples for a query.
        
        Args:
            complexity: Complexity level (simple, moderate, complex)
            query: User's query
            
        Returns:
            List of relevant examples
        """
        examples = self.few_shot_examples.get(complexity, [])
        
        if not examples:
            return []
        
        # Simple keyword matching for relevance
        query_words = set(query.lower().split())
        
        scored_examples = []
        for example in examples:
            example_words = set(example['query'].lower().split())
            overlap = len(query_words.intersection(example_words))
            scored_examples.append((overlap, example))
        
        # Sort by relevance score
        scored_examples.sort(key=lambda x: x[0], reverse=True)
        
        return [example for _, example in scored_examples]
    
    def enhance_response_formatting(self, response: str, complexity: QuestionComplexity) -> str:
        """Enhance response formatting based on complexity level.
        
        Args:
            response: Raw response
            complexity: Question complexity level
            
        Returns:
            Enhanced formatted response
        """
        if complexity == QuestionComplexity.SIMPLE:
            # Keep simple responses clean and direct
            return self._format_simple_response(response)
        elif complexity == QuestionComplexity.MODERATE:
            # Add structure to moderate responses
            return self._format_moderate_response(response)
        else:
            # Ensure complex responses maintain thinking process
            return self._format_complex_response(response)
    
    def _format_simple_response(self, response: str) -> str:
        """Format simple responses for clarity."""
        # Very minimal formatting - just clean whitespace
        response = re.sub(r'\n\n+', '\n\n', response)  # Normalize spacing
        return response.strip()
    
    def _format_moderate_response(self, response: str) -> str:
        """Format moderate responses with clear structure."""
        # Minimal formatting - just clean whitespace and normalize bullets
        response = re.sub(r'\n\n+', '\n\n', response)
        return response.strip()
    
    def _format_complex_response(self, response: str) -> str:
        """Format complex responses maintaining Chain-of-Thought structure."""
        # Keep chain-of-thought structure intact, just clean whitespace
        response = re.sub(r'\n\n+', '\n\n', response)
        return response.strip()


# Global instance for easy access
hybrid_prompting = HybridPromptingSystem()


def get_hybrid_prompt(
    query: str, 
    context: str, 
    domain: str = "default",
    chat_history: List[Dict[str, str]] = None
) -> Tuple[str, QuestionComplexity]:
    """Convenience function to get a hybrid prompt.
    
    Args:
        query: User's question
        context: Document context
        domain: Domain context
        chat_history: Previous conversation
        
    Returns:
        Tuple of (prompt, complexity_level)
    """
    system = HybridPromptingSystem(domain)
    complexity = system.detect_question_complexity(query)
    prompt = system.generate_prompt(query, context, chat_history)
    return prompt, complexity
