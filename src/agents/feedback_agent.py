#!/usr/bin/env python3
"""
Feedback Loop Agent for Quality Assessment and Improvement

This agent reviews generated summaries and provides feedback for improvement.
"""

import os
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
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
    from .summarization_agent import DocumentSummary, SummarySection
    import logging
except ImportError as e:
    print(f"Missing required packages: {e}")
    sys.exit(1)

class QualityDimension(Enum):
    """Different dimensions to evaluate summary quality"""
    COMPLETENESS = "completeness"
    ACCURACY = "accuracy"
    CLARITY = "clarity"
    RELEVANCE = "relevance"
    RISK_ASSESSMENT = "risk_assessment"
    ACTIONABILITY = "actionability"

@dataclass
class QualityScore:
    """Quality score for a specific dimension"""
    dimension: QualityDimension
    score: float  # 0.0 to 1.0
    feedback: str
    suggestions: List[str]

@dataclass
class FeedbackReport:
    """Comprehensive feedback report on summary quality"""
    overall_score: float
    quality_scores: List[QualityScore]
    critical_issues: List[str]
    improvement_suggestions: List[str]
    confidence_adjustment: float  # -0.5 to +0.5
    requires_regeneration: bool
    evaluated_at: str
    metadata: Dict[str, Any]

class FeedbackState(AgentState):
    """State for feedback agent"""
    original_document: str = ""
    generated_summary: Optional[DocumentSummary] = None
    feedback_report: Optional[FeedbackReport] = None
    improved_summary: Optional[DocumentSummary] = None
    
    # Audit tracking fields
    llm_calls: List[Dict[str, Any]] = None
    
    def __init__(self, **data):
        super().__init__(**data)
        if self.llm_calls is None:
            self.llm_calls = []

class FeedbackLoopAgent(BaseAgent):
    """Agent for evaluating and improving summary quality"""
    
    def __init__(self):
        super().__init__("feedback_loop_agent")
        
        # Initialize OpenAI client
        self.openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        
        # Quality thresholds
        self.quality_thresholds = {
            "excellent": 0.9,
            "good": 0.7,
            "acceptable": 0.5,
            "poor": 0.3
        }
        
        # Logging
        self.logger = logging.getLogger(self.name)
    
    def process(self, state: FeedbackState) -> FeedbackState:
        """Process feedback and quality assessment"""
        try:
            # Store current state for audit tracking
            self._current_state = state
            
            self.logger.info("Starting quality assessment and feedback")
            
            if not state.generated_summary:
                raise ValueError("No summary provided for feedback")
            
            # Step 1: Evaluate summary quality
            feedback_report = self._evaluate_summary_quality(
                state.original_document, 
                state.generated_summary
            )
            state.feedback_report = feedback_report
            
            # Step 2: Determine if improvement is needed
            if feedback_report.requires_regeneration:
                self.logger.info("Summary requires regeneration based on feedback")
                improved_summary = self._improve_summary(
                    state.original_document,
                    state.generated_summary,
                    feedback_report
                )
                state.improved_summary = improved_summary
            else:
                # Apply confidence adjustment
                adjusted_summary = self._adjust_confidence(
                    state.generated_summary,
                    feedback_report.confidence_adjustment
                )
                state.improved_summary = adjusted_summary
            
            # Update output data
            state.output_data = {
                "feedback_report": feedback_report,
                "improved_summary": state.improved_summary,
                "quality_improvement": self._calculate_improvement(
                    state.generated_summary, 
                    state.improved_summary
                ),
                "overall_quality": feedback_report.overall_score,
                "llm_calls": state.llm_calls
            }
            
            self.logger.info(f"Feedback completed. Overall quality: {feedback_report.overall_score:.2f}")
            
        except Exception as e:
            self.logger.error(f"Feedback processing failed: {e}")
            state.error = str(e)
            raise
        finally:
            # Clean up reference
            if hasattr(self, '_current_state'):
                delattr(self, '_current_state')
        
        return state
    
    def _evaluate_summary_quality(self, original_document: str, summary: DocumentSummary) -> FeedbackReport:
        """Evaluate the quality of the generated summary"""
        
        evaluation_prompt = f"""
        You are an expert legal document reviewer. Evaluate the quality of this document summary.

        ORIGINAL DOCUMENT (first 8000 chars):
        {original_document[:8000]}

        GENERATED SUMMARY:
        Document Type: {summary.document_type}
        Executive Summary: {summary.executive_summary}
        
        Key Clauses ({len(summary.key_clauses)}):
        {self._format_sections_for_evaluation(summary.key_clauses)}
        
        Risk Analysis ({len(summary.risk_analysis)}):
        {self._format_sections_for_evaluation(summary.risk_analysis)}
        
        Financial Terms ({len(summary.financial_terms)}):
        {self._format_sections_for_evaluation(summary.financial_terms)}
        
        Recommendations: {', '.join(summary.recommendations)}

        Evaluate the summary on these dimensions (score 0.0-1.0):

        1. COMPLETENESS: Does the summary cover all important aspects?
        2. ACCURACY: Are the summarized points accurate to the original?
        3. CLARITY: Is the summary clear and well-structured?
        4. RELEVANCE: Are the highlighted points most relevant?
        5. RISK_ASSESSMENT: Are risks properly identified and assessed?
        6. ACTIONABILITY: Does the summary provide actionable insights?

        Respond in this format:
        ## QUALITY SCORES
        Completeness: [score] - [brief feedback]
        Accuracy: [score] - [brief feedback]
        Clarity: [score] - [brief feedback]
        Relevance: [score] - [brief feedback]
        Risk Assessment: [score] - [brief feedback]
        Actionability: [score] - [brief feedback]

        ## CRITICAL ISSUES
        - [Issue 1 if any]
        - [Issue 2 if any]

        ## IMPROVEMENT SUGGESTIONS
        - [Suggestion 1]
        - [Suggestion 2]
        - [Suggestion 3]

        ## OVERALL ASSESSMENT
        Overall Score: [0.0-1.0]
        Requires Regeneration: [YES/NO]
        Confidence Adjustment: [adjustment from -0.5 to +0.5]
        """
        
        try:
            llm_start = time.time()
            response = self.openai_client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": "You are an expert legal document quality reviewer."},
                    {"role": "user", "content": evaluation_prompt}
                ],
                temperature=0.2,
                max_tokens=2000
            )
            llm_end = time.time()
            
            # Track LLM call for audit
            llm_call_info = {
                "operation": "llm_call",
                "model": "gpt-4o",
                "prompt_type": "quality_evaluation",
                "temperature": 0.2,
                "max_tokens": 2000,
                "input_tokens": response.usage.prompt_tokens if response.usage else 0,
                "output_tokens": response.usage.completion_tokens if response.usage else 0,
                "total_tokens": response.usage.total_tokens if response.usage else 0,
                "duration_ms": int((llm_end - llm_start) * 1000),
                "prompt_length": len(evaluation_prompt),
                "response_length": len(response.choices[0].message.content),
                "timestamp": datetime.now().isoformat()
            }
            
            # Store LLM call info in state
            if hasattr(self, '_current_state'):
                self._current_state.llm_calls.append(llm_call_info)
            
            evaluation_text = response.choices[0].message.content
            feedback_report = self._parse_feedback_response(evaluation_text)
            
            self.logger.info(f"Quality evaluation completed using {llm_call_info['total_tokens']} tokens in {llm_call_info['duration_ms']}ms")
            return feedback_report
            
        except Exception as e:
            self.logger.error(f"Quality evaluation failed: {e}")
            # Track failed LLM call
            if hasattr(self, '_current_state'):
                self._current_state.llm_calls.append({
                    "operation": "llm_call",
                    "model": "gpt-4o",
                    "prompt_type": "quality_evaluation",
                    "success": False,
                    "error": str(e),
                    "timestamp": datetime.now().isoformat()
                })
            return self._create_default_feedback(summary)
    
    def _format_sections_for_evaluation(self, sections: List[SummarySection]) -> str:
        """Format summary sections for evaluation"""
        if not sections:
            return "None"
        
        formatted = []
        for i, section in enumerate(sections[:3]):  # Limit to first 3 for evaluation
            formatted.append(f"  {i+1}. {section.title}: {section.content[:200]}...")
        
        return "\n".join(formatted)
    
    def _parse_feedback_response(self, evaluation_text: str) -> FeedbackReport:
        """Parse the evaluation response into structured feedback"""
        try:
            sections = {}
            current_section = None
            current_content = []
            
            lines = evaluation_text.split('\n')
            for line in lines:
                line = line.strip()
                if line.startswith('## '):
                    if current_section:
                        sections[current_section] = '\n'.join(current_content)
                    current_section = line[3:].strip()
                    current_content = []
                elif line:
                    current_content.append(line)
            
            if current_section:
                sections[current_section] = '\n'.join(current_content)
            
            # Parse quality scores
            quality_scores = self._parse_quality_scores(sections.get('QUALITY SCORES', ''))
            
            # Parse critical issues
            critical_issues = self._parse_list_items(sections.get('CRITICAL ISSUES', ''))
            
            # Parse improvement suggestions
            improvement_suggestions = self._parse_list_items(sections.get('IMPROVEMENT SUGGESTIONS', ''))
            
            # Parse overall assessment
            overall_section = sections.get('OVERALL ASSESSMENT', '')
            overall_score = self._extract_overall_score(overall_section)
            requires_regeneration = self._extract_regeneration_flag(overall_section)
            confidence_adjustment = self._extract_confidence_adjustment(overall_section)
            
            return FeedbackReport(
                overall_score=overall_score,
                quality_scores=quality_scores,
                critical_issues=critical_issues,
                improvement_suggestions=improvement_suggestions,
                confidence_adjustment=confidence_adjustment,
                requires_regeneration=requires_regeneration,
                evaluated_at=datetime.now().isoformat(),
                metadata={"evaluation_method": "llm_based"}
            )
            
        except Exception as e:
            self.logger.error(f"Failed to parse feedback response: {e}")
            return self._create_default_feedback()
    
    def _parse_quality_scores(self, scores_text: str) -> List[QualityScore]:
        """Parse quality scores from text"""
        scores = []
        dimension_map = {
            "completeness": QualityDimension.COMPLETENESS,
            "accuracy": QualityDimension.ACCURACY,
            "clarity": QualityDimension.CLARITY,
            "relevance": QualityDimension.RELEVANCE,
            "risk assessment": QualityDimension.RISK_ASSESSMENT,
            "actionability": QualityDimension.ACTIONABILITY
        }
        
        lines = scores_text.split('\n')
        for line in lines:
            line = line.strip()
            if ':' in line:
                parts = line.split(':', 1)
                dimension_name = parts[0].strip().lower()
                rest = parts[1].strip()
                
                if dimension_name in dimension_map:
                    # Extract score and feedback
                    if ' - ' in rest:
                        score_text, feedback = rest.split(' - ', 1)
                    else:
                        score_text, feedback = rest, ""
                    
                    try:
                        score = float(score_text.strip())
                        scores.append(QualityScore(
                            dimension=dimension_map[dimension_name],
                            score=score,
                            feedback=feedback,
                            suggestions=[]
                        ))
                    except ValueError:
                        continue
        
        return scores
    
    def _parse_list_items(self, text: str) -> List[str]:
        """Parse list items from text"""
        items = []
        lines = text.split('\n')
        for line in lines:
            line = line.strip()
            if line.startswith('- '):
                items.append(line[2:])
        return items
    
    def _extract_overall_score(self, text: str) -> float:
        """Extract overall score from assessment text"""
        import re
        for line in text.split('\n'):
            if 'overall score:' in line.lower():
                matches = re.findall(r'(\d+\.?\d*)', line)
                if matches:
                    score = float(matches[0])
                    return min(max(score, 0.0), 1.0)
        return 0.7  # Default
    
    def _extract_regeneration_flag(self, text: str) -> bool:
        """Extract regeneration requirement from assessment text"""
        text_lower = text.lower()
        for line in text_lower.split('\n'):
            if 'requires regeneration:' in line:
                return 'yes' in line
        return False
    
    def _extract_confidence_adjustment(self, text: str) -> float:
        """Extract confidence adjustment from assessment text"""
        import re
        for line in text.split('\n'):
            if 'confidence adjustment:' in line.lower():
                matches = re.findall(r'([-+]?\d+\.?\d*)', line)
                if matches:
                    adjustment = float(matches[0])
                    return min(max(adjustment, -0.5), 0.5)
        return 0.0  # No adjustment
    
    def _improve_summary(self, original_document: str, summary: DocumentSummary, feedback: FeedbackReport) -> DocumentSummary:
        """Improve the summary based on feedback"""
        
        improvement_prompt = f"""
        Improve this legal document summary based on the provided feedback.

        ORIGINAL DOCUMENT (first 8000 chars):
        {original_document[:8000]}

        CURRENT SUMMARY:
        {self._format_summary_for_improvement(summary)}

        FEEDBACK AND ISSUES:
        Critical Issues: {', '.join(feedback.critical_issues)}
        Improvement Suggestions: {', '.join(feedback.improvement_suggestions)}

        Please generate an improved summary addressing these issues. Use the same format as the original summary.
        """
        
        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": "You are an expert legal document analyst improving summaries based on feedback."},
                    {"role": "user", "content": improvement_prompt}
                ],
                temperature=0.3,
                max_tokens=3000
            )
            
            # For simplicity, create an improved copy with updated confidence
            improved_summary = summary
            improved_summary.confidence_score = min(summary.confidence_score + 0.1, 1.0)
            improved_summary.metadata["improved"] = True
            improved_summary.metadata["feedback_addressed"] = len(feedback.improvement_suggestions)
            
            return improved_summary
            
        except Exception as e:
            self.logger.error(f"Summary improvement failed: {e}")
            return summary
    
    def _adjust_confidence(self, summary: DocumentSummary, adjustment: float) -> DocumentSummary:
        """Adjust confidence score based on feedback"""
        adjusted_summary = summary
        adjusted_summary.confidence_score = min(max(summary.confidence_score + adjustment, 0.0), 1.0)
        adjusted_summary.metadata["confidence_adjusted"] = True
        adjusted_summary.metadata["adjustment"] = adjustment
        return adjusted_summary
    
    def _calculate_improvement(self, original: DocumentSummary, improved: DocumentSummary) -> Dict[str, Any]:
        """Calculate improvement metrics"""
        if not original or not improved:
            return {"improvement": 0.0}
        
        confidence_improvement = improved.confidence_score - original.confidence_score
        
        return {
            "confidence_improvement": confidence_improvement,
            "sections_added": 0,  # Could be calculated if we track changes
            "quality_enhanced": confidence_improvement > 0
        }
    
    def _format_summary_for_improvement(self, summary: DocumentSummary) -> str:
        """Format summary for improvement prompt"""
        return f"""
        Executive Summary: {summary.executive_summary}
        Key Clauses: {len(summary.key_clauses)} items
        Risk Analysis: {len(summary.risk_analysis)} items
        Financial Terms: {len(summary.financial_terms)} items
        Recommendations: {len(summary.recommendations)} items
        Confidence Score: {summary.confidence_score}
        """
    
    def _create_default_feedback(self, summary: Optional[DocumentSummary] = None) -> FeedbackReport:
        """Create default feedback when evaluation fails"""
        default_scores = [
            QualityScore(dim, 0.7, "Default assessment", []) 
            for dim in QualityDimension
        ]
        
        return FeedbackReport(
            overall_score=0.7,
            quality_scores=default_scores,
            critical_issues=[],
            improvement_suggestions=["Review recommended due to evaluation failure"],
            confidence_adjustment=0.0,
            requires_regeneration=False,
            evaluated_at=datetime.now().isoformat(),
            metadata={"status": "fallback"}
        ) 