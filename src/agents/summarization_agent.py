#!/usr/bin/env python3
"""
Legal Document Summarization Agent

This agent specializes in creating structured summaries of legal documents
with executive summaries, key clauses, risks, and contextual insights.
"""

import os
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional
from dataclasses import dataclass
from enum import Enum
import json
from datetime import datetime
import time

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent))

try:
    from openai import OpenAI
    from .base_agent import BaseAgent, AgentState
    from .optimized_weaviate_agent import OptimizedWeaviateAgent
    from ..indexing_strategy import IndexType
    import logging
except ImportError as e:
    print(f"Missing required packages: {e}")
    sys.exit(1)

class SummarizationStrategy(Enum):
    """Different summarization strategies based on document type"""
    FINANCIAL_TERMS = "financial_terms"
    LEGAL_CLAUSES = "legal_clauses" 
    RISK_ASSESSMENT = "risk_assessment"
    CONTRACTUAL_OBLIGATIONS = "contractual_obligations"
    REGULATORY_COMPLIANCE = "regulatory_compliance"

@dataclass
class SummarySection:
    """A section of the summary with structured content"""
    title: str
    content: str
    confidence_score: float
    supporting_quotes: List[str]
    risk_level: str  # "LOW", "MEDIUM", "HIGH"
    metadata: Dict[str, Any]

@dataclass
class DocumentSummary:
    """Complete structured summary of a legal document"""
    document_type: str
    document_title: str
    executive_summary: str
    key_clauses: List[SummarySection]
    risk_analysis: List[SummarySection]
    financial_terms: List[SummarySection]
    regulatory_compliance: List[SummarySection]
    recommendations: List[str]
    confidence_score: float
    context_sources: List[str]
    generated_at: str
    metadata: Dict[str, Any]
    
    # Enhanced UI-friendly fields
    key_highlights: List[str] = None
    document_metrics: Dict[str, Any] = None
    overall_risk_score: str = "MEDIUM"  # "LOW", "MEDIUM", "HIGH"
    quality_metrics: Dict[str, float] = None
    financial_summary: Dict[str, Any] = None
    risk_categories: List[Dict[str, Any]] = None
    mitigation_strategies: List[Dict[str, Any]] = None
    
    def __post_init__(self):
        if self.key_highlights is None:
            self.key_highlights = []
        if self.document_metrics is None:
            self.document_metrics = {}
        if self.quality_metrics is None:
            self.quality_metrics = {}
        if self.financial_summary is None:
            self.financial_summary = {}
        if self.risk_categories is None:
            self.risk_categories = []
        if self.mitigation_strategies is None:
            self.mitigation_strategies = []

class SummarizationState(AgentState):
    """State for summarization agent"""
    document_content: str = ""
    document_type: str = ""
    document_metadata: Dict[str, Any] = None
    vector_context: List[Dict[str, Any]] = None
    summary_strategy: SummarizationStrategy = None
    generated_summary: Optional[DocumentSummary] = None
    
    # Audit tracking fields
    llm_calls: List[Dict[str, Any]] = None
    context_retrieval_calls: List[Dict[str, Any]] = None
    
    def __init__(self, **data):
        super().__init__(**data)
        if self.document_metadata is None:
            self.document_metadata = {}
        if self.vector_context is None:
            self.vector_context = []
        if self.llm_calls is None:
            self.llm_calls = []
        if self.context_retrieval_calls is None:
            self.context_retrieval_calls = []

class LegalSummarizationAgent(BaseAgent):
    """Advanced legal document summarization agent"""
    
    def __init__(self):
        super().__init__("legal_summarization_agent")
        
        # Initialize OpenAI client
        self.openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        
        # Initialize Weaviate agent for context retrieval
        self.weaviate_agent = OptimizedWeaviateAgent()
        
        # Document type to strategy mapping
        self.strategy_mapping = {
            "term_sheet": [SummarizationStrategy.FINANCIAL_TERMS, SummarizationStrategy.RISK_ASSESSMENT],
            "contract": [SummarizationStrategy.CONTRACTUAL_OBLIGATIONS, SummarizationStrategy.LEGAL_CLAUSES],
            "credit_agreement": [SummarizationStrategy.FINANCIAL_TERMS, SummarizationStrategy.RISK_ASSESSMENT],
            "court_filing": [SummarizationStrategy.LEGAL_CLAUSES, SummarizationStrategy.REGULATORY_COMPLIANCE],
            "merger_agreement": [SummarizationStrategy.CONTRACTUAL_OBLIGATIONS, SummarizationStrategy.FINANCIAL_TERMS],
            "general": [SummarizationStrategy.LEGAL_CLAUSES, SummarizationStrategy.RISK_ASSESSMENT]
        }
        
        # Logging
        self.logger = logging.getLogger(self.name)
    
    def process(self, state: SummarizationState) -> SummarizationState:
        """Process document summarization"""
        try:
            # Store current state for audit tracking
            self._current_state = state
            
            self.logger.info(f"Starting summarization for document type: {state.document_type}")
            
            # Step 1: Determine summarization strategy
            strategies = self._determine_strategies(state.document_type)
            state.summary_strategy = strategies[0] if strategies else SummarizationStrategy.LEGAL_CLAUSES
            
            # Step 2: Retrieve relevant context from vector DB
            context = self._retrieve_context(state.document_content, state.document_type)
            state.vector_context = context
            
            # Step 3: Generate structured summary
            summary = self._generate_structured_summary(state)
            state.generated_summary = summary
            
            # Update output data
            state.output_data = {
                "summary": summary,
                "strategy_used": state.summary_strategy.value,
                "context_sources": len(context),
                "confidence_score": summary.confidence_score if summary else 0.0,
                "llm_calls": state.llm_calls,
                "context_retrieval_calls": state.context_retrieval_calls
            }
            
            self.logger.info(f"Summarization completed with confidence: {summary.confidence_score if summary else 0.0}")
            
        except Exception as e:
            self.logger.error(f"Summarization failed: {e}")
            state.error = str(e)
            raise
        finally:
            # Clean up reference
            if hasattr(self, '_current_state'):
                delattr(self, '_current_state')
        
        return state
    
    def _determine_strategies(self, document_type: str) -> List[SummarizationStrategy]:
        """Determine best summarization strategies for document type"""
        return self.strategy_mapping.get(document_type, self.strategy_mapping["general"])
    
    def _retrieve_context(self, content: str, doc_type: str) -> List[Dict[str, Any]]:
        """Retrieve relevant context from vector database"""
        try:
            retrieval_start = time.time()
            
            # Create query vector from document content
            embedding_start = time.time()
            query_response = self.openai_client.embeddings.create(
                input=content[:8000],  # Limit input size
                model="text-embedding-3-small",
                dimensions=384  # Match Pinecone index dimension
            )
            query_vector = query_response.data[0].embedding
            embedding_end = time.time()
            
            # Track embedding call
            embedding_call = {
                "operation": "embedding_generation",
                "model": "text-embedding-3-small",
                "input_length": len(content[:8000]),
                "duration_ms": int((embedding_end - embedding_start) * 1000),
                "timestamp": datetime.now().isoformat()
            }
            
            # Search across multiple indices for context
            context_results = []
            pinecone_calls = []
            
            # Check if collections are available before querying
            available_collections = [idx for idx in [IndexType.SEMANTIC, IndexType.LEGAL_ENTITIES, IndexType.CITATIONS] 
                                   if idx in self.weaviate_agent.collections]
            
            if not available_collections:
                self.logger.warning("No Weaviate collections available for context retrieval")
                return []
            
            # Use Weaviate intelligent search
            try:
                search_start = time.time()
                query_context = {"document_type": doc_type, "top_k": 10}
                search_results = self.weaviate_agent.intelligent_search(query_vector, query_context)
                search_end = time.time()
                
                context_results.extend(search_results)
                weaviate_calls = [{
                    "operation": "weaviate_query",
                    "query_type": "intelligent_search",
                    "top_k": 10,
                    "results_count": len(search_results),
                    "duration_ms": int((search_end - search_start) * 1000),
                    "filter_applied": doc_type if doc_type != "general" else None,
                    "timestamp": datetime.now().isoformat()
                }]
                
            except Exception as e:
                self.logger.error(f"Weaviate context retrieval failed: {e}")
                weaviate_calls = []
            
            # Format results
            formatted_results = []
            for result in context_results:
                properties = result.get("properties", {})
                formatted_results.append({
                    "content": properties.get("content", ""),
                    "score": result.get("score", 0.0),
                    "source": properties.get("chunk_id", "unknown"),
                    "metadata": properties
                })
            
            retrieval_end = time.time()
            
            # Store retrieval audit information in state if available
            if hasattr(self, '_current_state'):
                self._current_state.context_retrieval_calls.append(embedding_call)
                self._current_state.context_retrieval_calls.extend(weaviate_calls)
                self._current_state.context_retrieval_calls.append({
                    "operation": "context_retrieval_complete",
                    "total_results": len(formatted_results),
                    "total_duration_ms": int((retrieval_end - retrieval_start) * 1000),
                    "collections_queried": len(weaviate_calls),
                    "timestamp": datetime.now().isoformat()
                })
            
            self.logger.info(f"Retrieved {len(formatted_results)} context items in {(retrieval_end - retrieval_start):.2f}s")
            return formatted_results[:10]  # Limit to top 10 results
            
        except Exception as e:
            self.logger.error(f"Context retrieval failed: {e}")
            return []
    
    def _generate_structured_summary(self, state: SummarizationState) -> DocumentSummary:
        """Generate structured summary using OpenAI with context"""
        
        # Prepare context information
        context_text = "\n".join([
            f"Context {i+1}: {ctx['content'][:500]}" 
            for i, ctx in enumerate(state.vector_context[:5])
        ])
        
        # Create document type-specific prompt
        system_prompt = self._create_system_prompt(state.document_type)
        
        user_prompt = f"""
        Analyze the following legal document and create a comprehensive structured summary:

        DOCUMENT TYPE: {state.document_type}
        
        DOCUMENT CONTENT:
        {state.document_content[:15000]}  # Limit content size
        
        RELEVANT CONTEXT FROM DATABASE:
        {context_text}
        
        Please provide a structured analysis following the format specified in the system prompt.
        """
        
        try:
            llm_start = time.time()
            response = self.openai_client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.3,
                max_tokens=4000
            )
            llm_end = time.time()
            
            # Track LLM call for audit
            llm_call_info = {
                "operation": "llm_call",
                "model": "gpt-4o", 
                "prompt_type": "document_summarization",
                "temperature": 0.3,
                "max_tokens": 4000,
                "input_tokens": response.usage.prompt_tokens if response.usage else 0,
                "output_tokens": response.usage.completion_tokens if response.usage else 0,
                "total_tokens": response.usage.total_tokens if response.usage else 0,
                "duration_ms": int((llm_end - llm_start) * 1000),
                "prompt_length": len(system_prompt) + len(user_prompt),
                "response_length": len(response.choices[0].message.content),
                "context_items_used": len(state.vector_context),
                "timestamp": datetime.now().isoformat()
            }
            
            # Store LLM call info in state
            if hasattr(self, '_current_state'):
                self._current_state.llm_calls.append(llm_call_info)
            
            # Parse the response
            summary_text = response.choices[0].message.content
            
            # Add debug logging to see the actual response
            self.logger.info(f"Raw OpenAI response (first 500 chars): {summary_text[:500]}")
            lines_with_sections = [line.strip() for line in summary_text.split('\n') if line.strip().startswith('##')]
            self.logger.info(f"Raw OpenAI response sections found: {lines_with_sections}")
            
            summary = self._parse_summary_response(summary_text, state)
            
            self.logger.info(f"Generated summary using {llm_call_info['total_tokens']} tokens in {llm_call_info['duration_ms']}ms")
            return summary
            
        except Exception as e:
            self.logger.error(f"OpenAI summarization failed: {e}")
            # Track failed LLM call
            if hasattr(self, '_current_state'):
                self._current_state.llm_calls.append({
                    "operation": "llm_call",
                    "model": "gpt-4o",
                    "prompt_type": "document_summarization",
                    "success": False,
                    "error": str(e),
                    "timestamp": datetime.now().isoformat()
                })
            # Return fallback summary
            return self._create_fallback_summary(state)
    
    def _create_system_prompt(self, document_type: str) -> str:
        """Create document type-specific system prompt"""
        base_prompt = """You are an expert legal document analyst with deep expertise in financial and legal analysis. Your task is to create comprehensive, detailed, and actionable summaries that provide both high-level insights and granular analysis for legal professionals."""
        
        type_specific_prompts = {
            "term_sheet": """
            SPECIALIZATION: Investment Term Sheets and Financial Securities
            
            Focus Areas:
            - Investment structure and valuation methodology
            - Investor rights, preferences, and protection mechanisms
            - Liquidation waterfall scenarios and distribution priorities
            - Anti-dilution provisions and conversion mechanics
            - Board composition and voting control mechanisms
            - Financial terms: interest rates, dividends, participation rights
            - Exit scenarios and investor return calculations
            - Risk factors specific to the investment structure
            - Regulatory compliance and securities law considerations
            
            Analysis Requirements:
            - Quantify financial impacts wherever possible
            - Identify potential conflicts between investor classes
            - Assess alignment of interests between parties
            - Evaluate market standard vs. non-standard terms
            """,
            "contract": """
            SPECIALIZATION: Commercial Contracts and Business Agreements
            
            Focus Areas:
            - Performance obligations and deliverables for each party
            - Payment terms, milestones, and financial commitments
            - Risk allocation and liability limitations
            - Intellectual property rights and ownership
            - Confidentiality and non-disclosure obligations
            - Termination triggers and consequences
            - Dispute resolution mechanisms and governing law
            - Force majeure and business continuity provisions
            - Compliance requirements and regulatory considerations
            
            Analysis Requirements:
            - Map interdependencies between obligations
            - Identify asymmetric risk allocations
            - Assess enforceability of key provisions
            - Highlight unusual or market-atypical terms
            """,
            "credit_agreement": """
            SPECIALIZATION: Credit Facilities and Lending Agreements
            
            Focus Areas:
            - Credit facility structure and borrowing mechanics
            - Interest rate calculations and fee structures
            - Financial covenants and maintenance requirements
            - Security package and collateral arrangements
            - Default scenarios and acceleration triggers
            - Representations, warranties, and ongoing compliance
            - Permitted and restricted activities
            - Guarantee structures and credit enhancement
            - Regulatory capital and banking law compliance
            
            Analysis Requirements:
            - Calculate effective cost of capital
            - Model covenant compliance scenarios
            - Assess default probability and recovery mechanisms
            - Evaluate relative security positions
            """
        }
        
        specific_guidance = type_specific_prompts.get(document_type, """
        SPECIALIZATION: General Legal Document Analysis
        
        Focus Areas:
        - Key legal provisions and their business implications
        - Rights, obligations, and performance standards
        - Risk factors and mitigation strategies
        - Compliance requirements and regulatory considerations
        - Enforcement mechanisms and dispute resolution
        
        Analysis Requirements:
        - Provide comprehensive risk assessment
        - Identify implementation challenges
        - Assess legal and business implications
        """)
        
        return f"""{base_prompt}

        {specific_guidance}

        ENHANCED OUTPUT FORMAT (return as structured text with detailed analysis):

        ## EXECUTIVE SUMMARY
        [Provide a comprehensive 4-5 sentence executive summary that captures:
        - Document purpose and key commercial objectives
        - Primary parties and their roles
        - Most significant terms or provisions
        - Overall risk assessment and strategic implications]

        ## KEY HIGHLIGHTS
        - [Top 3-5 bullet points of most critical insights for quick scanning]
        - [Include quantified impacts, key deadlines, or critical decisions needed]
        - [Focus on actionable insights that executives need to know immediately]

        ## DOCUMENT METRICS
        - Document Type: [Specific classification with confidence level]
        - Estimated Pages: [Page count estimation]
        - Complexity Score: [1-10 scale with rationale]
        - Key Parties Count: [Number of primary parties/entities]
        - Financial Terms Count: [Number of significant financial provisions]
        - Risk Factors Count: [Number of identified risk areas]

        ## KEY CLAUSES
        ### Clause 1: [Detailed Title - e.g., "Investment Terms and Valuation Framework"]
        - Content: [Comprehensive description of the provision and its business impact]
        - Risk Level: [LOW/MEDIUM/HIGH] - [Detailed risk rationale and legal analysis]
        - Supporting Quote: "[Most relevant direct quote from document]"
        - Market Comparison: [How this compares to market standards]
        - Implementation: [Practical execution challenges or requirements]
        - Impact Category: [Financial/Operational/Legal/Regulatory]

        ### Clause 2: [Continue pattern for all major provisions]
        - Content: [Repeat comprehensive analysis format]
        - Risk Level: [LOW/MEDIUM/HIGH] - [Detailed assessment]
        - Supporting Quote: "[Direct quote from document]"
        - Market Comparison: [Market standard analysis]
        - Implementation: [Execution considerations]
        - Impact Category: [Financial/Operational/Legal/Regulatory]

        ### Clause 3: [Continue as needed]
        - Content: [Ensure coverage of all material terms]
        - Risk Level: [LOW/MEDIUM/HIGH] - [Assessment]
        - Supporting Quote: "[Supporting documentation quote]"
        - Market Comparison: [Industry comparison]
        - Implementation: [Practical considerations]
        - Impact Category: [Financial/Operational/Legal/Regulatory]

        ## RISK ANALYSIS
        ### Overall Risk Assessment: [LOW/MEDIUM/HIGH]

        ### Risk Category 1: Financial Risk
        - Description: [Detailed explanation of the risk and its triggers]
        - Impact: [LOW/MEDIUM/HIGH] - [Quantified impact where possible]
        - Likelihood: [LOW/MEDIUM/HIGH] - [Assessment of probability]
        - Mitigation: [Specific recommended actions and monitoring requirements]
        - Affected Parties: [Who bears this risk and how]
        - Timeline: [When this risk might materialize]

        ### Risk Category 2: Operational Risk
        - Description: [Continue comprehensive risk analysis pattern]
        - Impact: [LOW/MEDIUM/HIGH] - [Detailed impact assessment]
        - Likelihood: [LOW/MEDIUM/HIGH] - [Probability assessment]
        - Mitigation: [Risk mitigation strategies]
        - Affected Parties: [Risk allocation analysis]
        - Timeline: [Risk timeline assessment]

        ### Risk Category 3: Legal/Regulatory Risk
        - Description: [Ensure all material risk categories are covered]
        - Impact: [LOW/MEDIUM/HIGH] - [Impact severity analysis]
        - Likelihood: [LOW/MEDIUM/HIGH] - [Risk probability assessment]
        - Mitigation: [Compliance and mitigation strategies]
        - Affected Parties: [Risk distribution analysis]
        - Timeline: [When regulatory issues might arise]

        ## FINANCIAL TERMS
        ### Financial Summary
        - Total Transaction Value: [If applicable with confidence level]
        - Key Payment Terms: [Summary of payment structure]
        - Interest/Return Rates: [Key rates and mechanisms]
        - Security/Collateral: [Summary of security package]

        ### Term 1: [e.g., "Valuation and Pricing Mechanism"]
        - Description: [Detailed explanation of the financial term and calculation method]
        - Amount/Rate: [Specific numbers where available]
        - Impact: [Quantified financial implications and economic analysis]
        - Benchmarks: [Market standard comparisons and sensitivity analysis]
        - Tax Implications: [Relevant tax considerations]
        - Payment Schedule: [When payments are due]

        ### Term 2: [Continue pattern for all significant financial provisions]
        - Description: [Financial term analysis]
        - Amount/Rate: [Specific financial figures]
        - Impact: [Economic implications]
        - Benchmarks: [Market comparisons]
        - Tax Implications: [Tax considerations]
        - Payment Schedule: [Timing requirements]

        ## QUALITY ASSESSMENT
        - Document Clarity Score: [0.0-1.0] - [Rationale for score]
        - Completeness Score: [0.0-1.0] - [Assessment of missing information]
        - Legal Accuracy Score: [0.0-1.0] - [Assessment of legal soundness]
        - Business Impact Score: [0.0-1.0] - [Commercial significance assessment]
        - Enforceability Score: [0.0-1.0] - [Legal enforceability assessment]

        ## RECOMMENDATIONS
        ### High Priority (Immediate Action Required)
        - [Urgent action item with specific timeline and rationale]
        - [Critical risk mitigation with implementation steps]

        ### Medium Priority (Within 30 Days)
        - [Important consideration with strategic implications]
        - [Negotiation opportunity with advantage analysis]

        ### Low Priority (Monitoring/Long-term)
        - [Compliance requirement with monitoring framework]
        - [Long-term strategic consideration with forward-looking implications]

        ## CONFIDENCE SCORE
        [Score from 0.0 to 1.0 based on document clarity, completeness of analysis, and confidence in recommendations. Include brief rationale for the score.]

        IMPORTANT INSTRUCTIONS:
        - Provide specific, actionable insights rather than generic observations
        - Quote directly from the document to support key points
        - Quantify impacts wherever possible (financial, timeline, risk levels)
        - Consider both individual provisions and their interactions
        - Address both immediate and long-term implications
        - Maintain professional legal analysis standards while ensuring accessibility
        - Ensure each section has substantive content with detailed analysis
        - Include specific numbers, dates, and quantified assessments where available
        - Structure output for easy UI consumption with clear categorization
        """
    
    def _extract_sections(self, response_text: str) -> Dict[str, str]:
        """Extract sections from the response text"""
        sections = {}
        current_section = None
        current_content = []
        
        lines = response_text.split('\n')
        for line in lines:
            line = line.strip()
            if line.startswith('## '):
                if current_section:
                    sections[current_section] = '\n'.join(current_content)
                current_section = line[3:].strip()
                current_content = []
            elif line:
                current_content.append(line)
        
        # Add the last section
        if current_section:
            sections[current_section] = '\n'.join(current_content)
            
        return sections
    
    def _parse_summary_response(self, response_text: str, state: SummarizationState) -> DocumentSummary:
        """Parse the structured response from the LLM"""
        try:
            self.logger.info(f"Starting to parse response text of length {len(response_text)}")
            
            # Extract sections
            sections = self._extract_sections(response_text)
            self.logger.info(f"Extracted sections: {list(sections.keys())}")
            
            # Parse executive summary
            executive_summary = sections.get('EXECUTIVE SUMMARY', '').strip()
            self.logger.info(f"Executive summary length: {len(executive_summary)}")
            
            # Parse key highlights
            key_highlights = self._parse_key_highlights(sections.get('KEY HIGHLIGHTS', ''))
            self.logger.info(f"Parsed {len(key_highlights)} key highlights")
            
            # Parse document metrics
            document_metrics = self._parse_document_metrics(sections.get('DOCUMENT METRICS', ''))
            self.logger.info(f"Parsed document metrics: {document_metrics}")
            
            # Parse key clauses
            key_clauses = []
            if 'KEY CLAUSES' in sections:
                key_clauses = self._parse_clauses(sections['KEY CLAUSES'])
                self.logger.info(f"Parsed {len(key_clauses)} key clauses")
            else:
                self.logger.warning("KEY CLAUSES section not found in sections")
            
            # Parse risk analysis
            risk_analysis = []
            overall_risk_score = "MEDIUM"
            risk_categories = []
            if 'RISK ANALYSIS' in sections:
                risk_analysis, overall_risk_score, risk_categories = self._parse_risks_enhanced(sections['RISK ANALYSIS'])
                self.logger.info(f"Parsed {len(risk_analysis)} risk items with overall score: {overall_risk_score}")
            else:
                self.logger.warning("RISK ANALYSIS section not found in sections")
            
            # Parse financial terms
            financial_terms = []
            financial_summary = {}
            if 'FINANCIAL TERMS' in sections:
                financial_terms, financial_summary = self._parse_financial_terms_enhanced(sections['FINANCIAL TERMS'])
                self.logger.info(f"Parsed {len(financial_terms)} financial terms")
            else:
                self.logger.warning("FINANCIAL TERMS section not found in sections")
            
            # Parse quality assessment
            quality_metrics = self._parse_quality_assessment(sections.get('QUALITY ASSESSMENT', ''))
            self.logger.info(f"Parsed quality metrics: {quality_metrics}")
            
            # Parse recommendations
            recommendations = []
            mitigation_strategies = []
            if 'RECOMMENDATIONS' in sections:
                recommendations, mitigation_strategies = self._parse_recommendations_enhanced(sections['RECOMMENDATIONS'])
                self.logger.info(f"Parsed {len(recommendations)} recommendations and {len(mitigation_strategies)} mitigation strategies")
            else:
                self.logger.warning("RECOMMENDATIONS section not found in sections")
            
            # Parse confidence score
            confidence_score = self._parse_confidence_score(sections.get('CONFIDENCE SCORE', '0.8'))
            self.logger.info(f"Parsed confidence score: {confidence_score}")
            
            return DocumentSummary(
                document_type=state.document_type,
                document_title=state.document_metadata.get('filename', 'Unknown'),
                executive_summary=executive_summary,
                key_clauses=key_clauses,
                risk_analysis=risk_analysis,
                financial_terms=financial_terms,
                regulatory_compliance=[],  # TODO: Parse if needed
                recommendations=recommendations,
                confidence_score=confidence_score,
                context_sources=[ctx['source'] for ctx in state.vector_context],
                generated_at=datetime.now().isoformat(),
                metadata={
                    "strategy_used": state.summary_strategy.value if state.summary_strategy else "unknown",
                    "context_count": len(state.vector_context),
                    "document_length": len(state.document_content)
                },
                # Enhanced UI-friendly fields
                key_highlights=key_highlights,
                document_metrics=document_metrics,
                overall_risk_score=overall_risk_score,
                quality_metrics=quality_metrics,
                financial_summary=financial_summary,
                risk_categories=risk_categories,
                mitigation_strategies=mitigation_strategies
            )
            
        except Exception as e:
            self.logger.error(f"Error parsing summary response: {str(e)}")
            # Return basic result with just the raw text
            return self._create_fallback_summary(state)
    
    def _parse_clauses(self, clauses_text: str) -> List[SummarySection]:
        """Parse key clauses from text"""
        clauses = []
        current_clause = {}
        
        lines = clauses_text.split('\n')
        for line in lines:
            line = line.strip()
            if line.startswith('### '):
                if current_clause:
                    clauses.append(self._create_summary_section(current_clause))
                current_clause = {'title': line[4:]}
            elif line.startswith('- Content:'):
                current_clause['content'] = line[10:].strip()
            elif line.startswith('- Risk Level:'):
                current_clause['risk_level'] = line[13:].strip()
            elif line.startswith('- Supporting Quote:'):
                current_clause['quote'] = line[19:].strip().strip('"')
            elif line.startswith('- Market Comparison:'):
                current_clause['market_comparison'] = line[20:].strip()
            elif line.startswith('- Implementation:'):
                current_clause['implementation'] = line[17:].strip()
        
        if current_clause:
            clauses.append(self._create_summary_section(current_clause))
        
        return clauses
    
    def _parse_risks(self, risks_text: str) -> List[SummarySection]:
        """Parse risk analysis from text"""
        risks = []
        current_risk = {}
        
        lines = risks_text.split('\n')
        for line in lines:
            line = line.strip()
            if line.startswith('### '):
                if current_risk:
                    risks.append(self._create_summary_section(current_risk))
                current_risk = {'title': line[4:]}
            elif line.startswith('- Description:'):
                current_risk['content'] = line[14:].strip()
            elif line.startswith('- Impact:'):
                current_risk['risk_level'] = line[9:].strip()
            elif line.startswith('- Mitigation:'):
                current_risk['mitigation'] = line[13:].strip()
            elif line.startswith('- Affected Parties:'):
                current_risk['affected_parties'] = line[19:].strip()
            elif line.startswith('- Probability:'):
                current_risk['probability'] = line[14:].strip()
        
        if current_risk:
            risks.append(self._create_summary_section(current_risk))
        
        return risks
    
    def _parse_financial_terms(self, financial_text: str) -> List[SummarySection]:
        """Parse financial terms from text"""
        terms = []
        current_term = {}
        
        lines = financial_text.split('\n')
        for line in lines:
            line = line.strip()
            if line.startswith('### '):
                if current_term:
                    terms.append(self._create_summary_section(current_term))
                current_term = {'title': line[4:]}
            elif line.startswith('- Description:'):
                current_term['content'] = line[14:].strip()
            elif line.startswith('- Impact:'):
                current_term['impact'] = line[9:].strip()
            elif line.startswith('- Benchmarks:'):
                current_term['benchmarks'] = line[13:].strip()
            elif line.startswith('- Tax Implications:'):
                current_term['tax_implications'] = line[19:].strip()
        
        if current_term:
            terms.append(self._create_summary_section(current_term))
        
        return terms
    
    def _parse_recommendations(self, recommendations_text: str) -> List[str]:
        """Parse recommendations from text"""
        recommendations = []
        lines = recommendations_text.split('\n')
        for line in lines:
            line = line.strip()
            if line.startswith('- '):
                recommendations.append(line[2:])
        return recommendations
    
    def _parse_confidence_score(self, confidence_text: str) -> float:
        """Parse confidence score from text"""
        try:
            # Look for a number in the confidence text
            import re
            match = re.search(r'(\d+\.?\d*)', confidence_text)
            if match:
                score = float(match.group(1))
                # If it's a percentage (like 85), convert to decimal
                if score > 1:
                    score = score / 100
                return max(0.0, min(1.0, score))
            return 0.8  # Default confidence
        except:
            return 0.8
    
    def _create_summary_section(self, section_data: dict) -> SummarySection:
        """Create a SummarySection from parsed data"""
        return SummarySection(
            title=section_data.get('title', 'Unknown'),
            content=section_data.get('content', ''),
            confidence_score=0.8,  # Default
            supporting_quotes=[section_data.get('quote', '')],
            risk_level=section_data.get('risk_level', 'MEDIUM'),
            metadata=section_data
        )
    
    def _create_fallback_summary(self, state: SummarizationState) -> DocumentSummary:
        """Create a basic fallback summary when processing fails"""
        return DocumentSummary(
            document_type=state.document_type,
            document_title=state.document_metadata.get('filename', 'Unknown'),
            executive_summary="Summary generation failed. Please review document manually.",
            key_clauses=[],
            risk_analysis=[],
            financial_terms=[],
            regulatory_compliance=[],
            recommendations=["Manual review recommended"],
            confidence_score=0.1,
            context_sources=[],
            generated_at=datetime.now().isoformat(),
            metadata={"status": "fallback"}
        )
    
    def _parse_key_highlights(self, highlights_text: str) -> List[str]:
        """Parse key highlights from text"""
        highlights = []
        lines = highlights_text.split('\n')
        for line in lines:
            line = line.strip()
            if line.startswith('- '):
                highlights.append(line[2:])
        return highlights
    
    def _parse_document_metrics(self, metrics_text: str) -> Dict[str, Any]:
        """Parse document metrics from text"""
        metrics = {}
        lines = metrics_text.split('\n')
        for line in lines:
            line = line.strip()
            if ':' in line:
                key, value = line.split(':', 1)
                key = key.strip('- ').lower().replace(' ', '_')
                value = value.strip()
                metrics[key] = value
        return metrics
    
    def _parse_quality_assessment(self, quality_text: str) -> Dict[str, float]:
        """Parse quality assessment scores from text"""
        quality_metrics = {}
        lines = quality_text.split('\n')
        for line in lines:
            line = line.strip()
            if ':' in line and 'Score' in line:
                parts = line.split(':')
                if len(parts) >= 2:
                    key = parts[0].strip('- ').lower().replace(' ', '_').replace('_score', '')
                    try:
                        # Extract score from text like "[0.0-1.0] - rationale"
                        score_part = parts[1].split('-')[0].strip()
                        score_part = score_part.strip('[]')
                        if '.' in score_part:
                            score = float(score_part)
                            quality_metrics[key] = max(0.0, min(1.0, score))
                    except (ValueError, IndexError):
                        quality_metrics[key] = 0.8  # Default score
        
        # Ensure we have at least basic metrics
        if not quality_metrics:
            quality_metrics = {
                'document_clarity': 0.8,
                'completeness': 0.8, 
                'legal_accuracy': 0.8,
                'business_impact': 0.8,
                'enforceability': 0.8
            }
        
        return quality_metrics
    
    def _parse_risks_enhanced(self, risks_text: str) -> tuple[List[SummarySection], str, List[Dict[str, Any]]]:
        """Parse enhanced risk analysis with overall score and categories"""
        risks = []
        overall_risk_score = "MEDIUM"
        risk_categories = []
        current_risk = {}
        
        lines = risks_text.split('\n')
        for line in lines:
            line = line.strip()
            if line.startswith('### Overall Risk Assessment:'):
                overall_risk_score = line.split(':')[1].strip()
            elif line.startswith('### Risk Category'):
                if current_risk:
                    risk_section = self._create_summary_section(current_risk)
                    risks.append(risk_section)
                    risk_categories.append({
                        'category': current_risk.get('title', 'Unknown'),
                        'impact': current_risk.get('impact', 'MEDIUM'),
                        'likelihood': current_risk.get('likelihood', 'MEDIUM'),
                        'mitigation': current_risk.get('mitigation', ''),
                        'timeline': current_risk.get('timeline', 'Unknown')
                    })
                current_risk = {'title': line.split(':', 1)[1].strip() if ':' in line else line[4:]}
            elif line.startswith('- Description:'):
                current_risk['content'] = line[14:].strip()
            elif line.startswith('- Impact:'):
                current_risk['impact'] = line[9:].strip()
                current_risk['risk_level'] = line[9:].strip().split(' ')[0]  # Extract first word (LOW/MEDIUM/HIGH)
            elif line.startswith('- Likelihood:'):
                current_risk['likelihood'] = line[13:].strip()
            elif line.startswith('- Mitigation:'):
                current_risk['mitigation'] = line[13:].strip()
            elif line.startswith('- Affected Parties:'):
                current_risk['affected_parties'] = line[19:].strip()
            elif line.startswith('- Timeline:'):
                current_risk['timeline'] = line[11:].strip()
        
        # Add the last risk
        if current_risk:
            risk_section = self._create_summary_section(current_risk)
            risks.append(risk_section)
            risk_categories.append({
                'category': current_risk.get('title', 'Unknown'),
                'impact': current_risk.get('impact', 'MEDIUM'),
                'likelihood': current_risk.get('likelihood', 'MEDIUM'),
                'mitigation': current_risk.get('mitigation', ''),
                'timeline': current_risk.get('timeline', 'Unknown')
            })
        
        return risks, overall_risk_score, risk_categories
    
    def _parse_financial_terms_enhanced(self, financial_text: str) -> tuple[List[SummarySection], Dict[str, Any]]:
        """Parse enhanced financial terms with summary"""
        terms = []
        financial_summary = {}
        current_term = {}
        in_summary_section = False
        
        lines = financial_text.split('\n')
        for line in lines:
            line = line.strip()
            if line.startswith('### Financial Summary'):
                in_summary_section = True
                continue
            elif line.startswith('### Term'):
                in_summary_section = False
                if current_term:
                    terms.append(self._create_summary_section(current_term))
                current_term = {'title': line.split(':', 1)[1].strip() if ':' in line else line[4:]}
            elif in_summary_section and line.startswith('- '):
                # Parse financial summary items
                if ':' in line:
                    key, value = line[2:].split(':', 1)
                    key = key.strip().lower().replace(' ', '_')
                    financial_summary[key] = value.strip()
            elif line.startswith('- Description:'):
                current_term['content'] = line[14:].strip()
            elif line.startswith('- Amount/Rate:'):
                current_term['amount_rate'] = line[14:].strip()
            elif line.startswith('- Impact:'):
                current_term['impact'] = line[9:].strip()
            elif line.startswith('- Benchmarks:'):
                current_term['benchmarks'] = line[13:].strip()
            elif line.startswith('- Tax Implications:'):
                current_term['tax_implications'] = line[19:].strip()
            elif line.startswith('- Payment Schedule:'):
                current_term['payment_schedule'] = line[19:].strip()
        
        # Add the last term
        if current_term:
            terms.append(self._create_summary_section(current_term))
        
        return terms, financial_summary
    
    def _parse_recommendations_enhanced(self, recommendations_text: str) -> tuple[List[str], List[Dict[str, Any]]]:
        """Parse enhanced recommendations with priority and mitigation strategies"""
        recommendations = []
        mitigation_strategies = []
        current_priority = None
        
        lines = recommendations_text.split('\n')
        for line in lines:
            line = line.strip()
            if line.startswith('### '):
                current_priority = line[4:].strip()
            elif line.startswith('- ') and current_priority:
                recommendation = line[2:].strip()
                recommendations.append(f"[{current_priority}] {recommendation}")
                
                # Extract mitigation strategies (those that mention risk mitigation)
                if 'mitigation' in recommendation.lower() or 'risk' in recommendation.lower():
                    mitigation_strategies.append({
                        'strategy': recommendation,
                        'priority': current_priority,
                        'category': 'risk_mitigation'
                    })
        
        return recommendations, mitigation_strategies 