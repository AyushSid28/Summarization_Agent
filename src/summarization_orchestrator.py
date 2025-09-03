#!/usr/bin/env python3
"""
Legal Document Summarization Orchestrator

This orchestrator coordinates the complete summarization workflow:
1. Document processing and extraction
2. Summarization with context
3. Quality feedback and improvement
"""

import os
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field
from enum import Enum
import tempfile
import shutil
from datetime import datetime
import logging
import time
import spacy
import tiktoken

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / "src"))

try:
    # from src.agents.extraction_agent import ExtractionAgent, ExtractionState
    from src.agents.summarization_agent import LegalSummarizationAgent, SummarizationState, DocumentSummary
    from src.agents.feedback_agent import FeedbackLoopAgent, FeedbackState
    # Try to import extraction agent, but provide fallback if cv2 is missing
    try:
        from src.agents.extraction_agent import ExtractionAgent, ExtractionState
        EXTRACTION_AGENT_AVAILABLE = True
    except ImportError as extraction_err:
        print(f"Extraction agent not available: {extraction_err}")
        EXTRACTION_AGENT_AVAILABLE = False
    import PyPDF2
    from io import BytesIO
    # Try to import enhanced processor, but provide fallback
    try:
        from enhanced_processor import EnhancedLegalDocumentProcessor
    except ImportError:
        pass
except ImportError as e:
    print(f"Missing required packages: {e}")
    try:
        sys.path.append(str(Path(__file__).parent.parent / "src"))
        from src.agents.summarization_agent import LegalSummarizationAgent, SummarizationState, DocumentSummary
        from src.agents.feedback_agent import FeedbackLoopAgent, FeedbackState
        try:
            from src.agents.extraction_agent import ExtractionAgent, ExtractionState
            EXTRACTION_AGENT_AVAILABLE = True
        except ImportError as extraction_err:
            print(f"Extraction agent not available: {extraction_err}")
            EXTRACTION_AGENT_AVAILABLE = False
        try:
            from src.enhanced_processor import EnhancedLegalDocumentProcessor
        except ImportError:
            pass
        import PyPDF2
        from io import BytesIO
    except ImportError as e2:
        print(f"Could not import required modules: {e2}")
        sys.exit(1)

from src.assistant.session_manager import session_manager
from openai import OpenAI

class SummarizationWorkflowStatus(Enum):
    """Status of the summarization workflow"""
    INITIATED = "initiated"
    EXTRACTING = "extracting"
    SUMMARIZING = "summarizing"
    REVIEWING = "reviewing"
    IMPROVING = "improving"
    COMPLETED = "completed"
    FAILED = "failed"

@dataclass
class SummarizationRequest:
    """Request for document summarization"""
    document_content: bytes
    filename: str
    document_type: Optional[str] = None
    priority: str = "normal"  # "low", "normal", "high"
    include_context: bool = True
    require_feedback: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}

@dataclass
class AuditEntry:
    """Individual audit log entry"""
    timestamp: str
    step: str
    agent: str
    operation: str
    details: Dict[str, Any]
    duration_ms: Optional[int] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    model_used: Optional[str] = None
    confidence_score: Optional[float] = None
    success: bool = True
    error_message: Optional[str] = None

try:
    import spacy
    _NLP = spacy.load('en_core_web_sm')
except ImportError:
    _NLP = None
    print("spaCy is required for advanced chunking. Please install with 'pip install spacy' and download the model with 'python -m spacy download en_core_web_sm'.")

@dataclass
class SummarizationResult:
    """Result of document summarization"""
    request_id: str
    status: SummarizationWorkflowStatus
    document_summary: Optional[DocumentSummary]
    feedback_report: Optional[Dict[str, Any]]
    extraction_metadata: Dict[str, Any] = field(default_factory=dict)
    processing_time: float = 0.0
    confidence_score: float = 0.0
    error_message: Optional[str] = None
    created_at: str = ""
    completed_at: Optional[str] = None
    workflow_trace: List[Dict[str, Any]] = field(default_factory=list)
    audit_trail: List['AuditEntry'] = field(default_factory=list)

# Add a logger for embedding batch logs
embedding_batch_logger = logging.getLogger("embedding_batch")
embedding_batch_handler = logging.FileHandler("embedding_batch.log")
embedding_batch_handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
embedding_batch_logger.addHandler(embedding_batch_handler)
embedding_batch_logger.setLevel(logging.INFO)

class SummarizationOrchestrator:
    """Orchestrates the complete legal document summarization workflow"""
    
    def __init__(self, shared_session_manager=None):
        """Initialize the orchestrator with all required agents"""
        
        # Initialize agents
        self.extraction_agent = ExtractionAgent()
        self.summarization_agent = LegalSummarizationAgent()
        self.feedback_agent = FeedbackLoopAgent()
        
        # Initialize enhanced processor for document classification
        self.document_processor = EnhancedLegalDocumentProcessor()
        
        # Use shared session manager if provided, otherwise import global one
        if shared_session_manager:
            self.session_manager = shared_session_manager
        else:
            from src.assistant.session_manager import session_manager
            self.session_manager = session_manager
        
        # Workflow tracking
        self.active_workflows: Dict[str, SummarizationResult] = {}
        
        # Logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger("summarization_orchestrator")
        
        self.logger.info("Summarization orchestrator initialized")
        self.logger.info(f"Using session manager with ID: {id(self.session_manager)}")
    
    def _create_audit_entry(self, step: str, agent: str, operation: str, details: Dict[str, Any] = None,
                           start_time: float = None, end_time: float = None, **kwargs) -> AuditEntry:
        """Create an audit entry with standardized format"""
        if details is None:
            details = {}
        
        # Calculate duration_ms if start_time and end_time are provided and duration_ms is not already set
        if start_time and end_time and 'duration_ms' not in kwargs:
            kwargs['duration_ms'] = int((end_time - start_time) * 1000)
        
        return AuditEntry(
            timestamp=datetime.now().isoformat(),
            step=step,
            agent=agent,
            operation=operation,
            details=details,
            **kwargs
        )
    
    async def process_document(self, request: SummarizationRequest) -> SummarizationResult:
        """Process a document through the complete summarization workflow"""
        
        request_id = self._generate_request_id()
        start_time = datetime.now()
        workflow_trace = []
        audit_trail = []
        
        # Initialize result
        result = SummarizationResult(
            request_id=request_id,
            status=SummarizationWorkflowStatus.INITIATED,
            document_summary=None,
            feedback_report=None,
            extraction_metadata={},
            processing_time=0.0,
            confidence_score=0.0,
            error_message=None,
            created_at=start_time.isoformat(),
            completed_at=None,
            workflow_trace=workflow_trace,
            audit_trail=audit_trail
        )
        
        self.active_workflows[request_id] = result
        
        try:
            self.logger.info(f"Starting summarization workflow for {request.filename}")
            
            # Audit: Workflow initialization
            audit_trail.append(self._create_audit_entry(
                step="initialization",
                agent="orchestrator",
                operation="workflow_start",
                details={
                    "filename": request.filename,
                    "document_type": request.document_type,
                    "priority": request.priority,
                    "require_feedback": request.require_feedback,
                    "file_size_bytes": len(request.document_content)
                }
            ))
            
            # Step 1: Extract text from PDF
            workflow_trace.append({"step": "pdf_extraction", "started_at": datetime.now().isoformat()})
            step_start = time.time()
            
            audit_trail.append(self._create_audit_entry(
                step="pdf_extraction", 
                agent="orchestrator",
                operation="pdf_text_extraction_start",
                details={"method": "extraction_agent"}
            ))
            
            document_text = self._extract_text_from_pdf(request.document_content)
            step_end = time.time()
            
            workflow_trace[-1]["completed_at"] = datetime.now().isoformat()
            workflow_trace[-1]["text_length"] = len(document_text)
            
            audit_trail.append(self._create_audit_entry(
                step="pdf_extraction",
                agent="orchestrator", 
                operation="pdf_text_extraction_complete",
                details={
                    "text_length": len(document_text),
                    "pages_processed": document_text.count('\n\n') + 1,
                    "method": "extraction_agent"
                },
                start_time=step_start,
                end_time=step_end,
                success=True
            ))
            
            # Step 2: Classify document type if not provided
            if not request.document_type:
                workflow_trace.append({"step": "document_classification", "started_at": datetime.now().isoformat()})
                step_start = time.time()
                
                audit_trail.append(self._create_audit_entry(
                    step="document_classification",
                    agent="enhanced_processor",
                    operation="classification_start",
                    details={"text_preview": document_text[:500] + "..."}
                ))
                
                document_type = self._classify_document(document_text, request.filename)
                step_end = time.time()
                
                workflow_trace[-1]["completed_at"] = datetime.now().isoformat()
                workflow_trace[-1]["document_type"] = document_type
                
                audit_trail.append(self._create_audit_entry(
                    step="document_classification",
                    agent="enhanced_processor",
                    operation="classification_complete", 
                    details={
                        "classified_type": document_type,
                        "confidence_score": 0.8  # You could extract this from classifier
                    },
                    start_time=step_start,
                    end_time=step_end,
                    confidence_score=0.8
                ))
            else:
                document_type = request.document_type
                audit_trail.append(self._create_audit_entry(
                    step="document_classification",
                    agent="orchestrator",
                    operation="type_provided",
                    details={"document_type": document_type}
                ))
            
            # Step 3: Extract structured data (optional enhanced processing)
            result.status = SummarizationWorkflowStatus.EXTRACTING
            workflow_trace.append({"step": "extraction", "started_at": datetime.now().isoformat()})
            step_start = time.time()
            
            audit_trail.append(self._create_audit_entry(
                step="extraction",
                agent="extraction_agent",
                operation="metadata_extraction_start",
                details={
                    "document_type": document_type,
                    "text_length": len(document_text)
                }
            ))
            
            # Note: Text extraction already done by extraction agent, 
            # this step just captures any additional metadata needed
            result.extraction_metadata = {
                "text_length": len(document_text),
                "document_type": document_type,
                "extraction_method": "extraction_agent",
                "pages_estimated": document_text.count('\n\n') + 1
            }
            step_end = time.time()
            
            workflow_trace[-1]["completed_at"] = datetime.now().isoformat()
            workflow_trace[-1]["entities_found"] = 0  # Could extract entities here if needed
            
            audit_trail.append(self._create_audit_entry(
                step="extraction",
                agent="extraction_agent",
                operation="metadata_extraction_complete",
                details={
                    "extraction_method": result.extraction_metadata.get("extraction_method", "unknown"),
                    "entities_extracted": result.extraction_metadata.get("entities_found", 0),
                    "total_documents": result.extraction_metadata.get("total_documents", 0),
                    "average_confidence": result.extraction_metadata.get("average_confidence", 0.0)
                },
                start_time=step_start,
                end_time=step_end,
                confidence_score=result.extraction_metadata.get("average_confidence", 0.0)
            ))
            
            # Step 4: Generate summary
            result.status = SummarizationWorkflowStatus.SUMMARIZING
            workflow_trace.append({"step": "summarization", "started_at": datetime.now().isoformat()})
            step_start = time.time()
            
            audit_trail.append(self._create_audit_entry(
                step="summarization",
                agent="summarization_agent",
                operation="summary_generation_start",
                details={
                    "document_type": document_type,
                    "text_length": len(document_text),
                    "include_context": request.include_context
                }
            ))
            
            summarization_state = SummarizationState(
                agent_name="summarization_agent",
                document_content=document_text,
                document_type=document_type,
                document_metadata={"filename": request.filename, **request.metadata}
            )
            
            # Process with summarization agent
            processed_summary = self.summarization_agent.process(summarization_state)
            result.document_summary = processed_summary.generated_summary
            step_end = time.time()
            
            workflow_trace[-1]["completed_at"] = datetime.now().isoformat()
            workflow_trace[-1]["summary_confidence"] = result.document_summary.confidence_score if result.document_summary else 0.0
            
            # Capture context retrieval calls from summarization agent
            context_calls = processed_summary.output_data.get("context_retrieval_calls", []) if processed_summary.output_data else []
            for call in context_calls:
                audit_trail.append(self._create_audit_entry(
                    step="summarization",
                    agent="summarization_agent",
                    operation=call.get("operation", "context_operation"),
                    details={
                        "operation_type": call.get("operation", "unknown"),
                        "index": call.get("index", "unknown"),
                        "query_type": call.get("query_type", "unknown"),
                        "top_k": call.get("top_k", 0),
                        "results_count": call.get("results_count", 0),
                        "filter_applied": call.get("filter_applied"),
                        "total_results": call.get("total_results", 0),
                        "indices_queried": call.get("indices_queried", 0),
                        "input_length": call.get("input_length", 0)
                    },
                    duration_ms=call.get("duration_ms", 0),
                    model_used=call.get("model", None)
                ))
            
            # Capture LLM calls from summarization agent
            llm_calls = processed_summary.output_data.get("llm_calls", []) if processed_summary.output_data else []
            for call in llm_calls:
                audit_trail.append(self._create_audit_entry(
                    step="summarization",
                    agent="summarization_agent",
                    operation="llm_call",
                    details={
                        "model": call.get("model", "unknown"),
                        "prompt_type": call.get("prompt_type", "unknown"),
                        "prompt_length": call.get("prompt_length", 0),
                        "response_length": call.get("response_length", 0),
                        "temperature": call.get("temperature", 0),
                        "max_tokens": call.get("max_tokens", 0),
                        "context_items_used": call.get("context_items_used", 0),
                        "success": call.get("success", True)
                    },
                    input_tokens=call.get("input_tokens", 0),
                    output_tokens=call.get("output_tokens", 0),
                    model_used=call.get("model", "unknown"),
                    duration_ms=call.get("duration_ms", 0),
                    success=call.get("success", True),
                    error_message=call.get("error") if not call.get("success", True) else None
                ))
            
            audit_trail.append(self._create_audit_entry(
                step="summarization",
                agent="summarization_agent",
                operation="summary_generation_complete",
                details={
                    "summary_sections": len(result.document_summary.key_clauses) if result.document_summary else 0,
                    "recommendations_count": len(result.document_summary.recommendations) if result.document_summary else 0,
                    "risk_items_count": len(result.document_summary.risk_analysis) if result.document_summary else 0,
                    "context_sources_used": len(getattr(processed_summary, 'vector_context', [])),
                    "llm_calls_made": len(llm_calls),
                    "context_calls_made": len(context_calls),
                    "total_tokens_used": sum(call.get("total_tokens", 0) for call in llm_calls)
                },
                start_time=step_start,
                end_time=step_end,
                confidence_score=result.document_summary.confidence_score if result.document_summary else 0.0
            ))
            
            # Step 5: Quality feedback and improvement (if requested)
            if request.require_feedback and result.document_summary:
                result.status = SummarizationWorkflowStatus.REVIEWING
                workflow_trace.append({"step": "quality_review", "started_at": datetime.now().isoformat()})
                step_start = time.time()
                
                audit_trail.append(self._create_audit_entry(
                    step="quality_review",
                    agent="feedback_agent",
                    operation="quality_assessment_start",
                    details={
                        "original_confidence": result.document_summary.confidence_score,
                        "summary_length": len(str(result.document_summary))
                    }
                ))
                
                feedback_state = FeedbackState(
                    agent_name="feedback_agent",
                    original_document=document_text,
                    generated_summary=result.document_summary
                )
                
                # Process with feedback agent
                processed_feedback = self.feedback_agent.process(feedback_state)
                result.feedback_report = processed_feedback.output_data
                step_end = time.time()
                
                # Capture LLM calls from feedback agent
                feedback_llm_calls = processed_feedback.output_data.get("llm_calls", []) if processed_feedback.output_data else []
                for call in feedback_llm_calls:
                    audit_trail.append(self._create_audit_entry(
                        step="quality_review",
                        agent="feedback_agent",
                        operation="llm_call",
                        details={
                            "model": call.get("model", "unknown"),
                            "prompt_type": call.get("prompt_type", "quality_assessment"),
                            "evaluation_criteria": call.get("evaluation_criteria", []),
                            "temperature": call.get("temperature", 0),
                            "max_tokens": call.get("max_tokens", 0),
                            "prompt_length": call.get("prompt_length", 0),
                            "response_length": call.get("response_length", 0),
                            "success": call.get("success", True)
                        },
                        input_tokens=call.get("input_tokens", 0),
                        output_tokens=call.get("output_tokens", 0),
                        model_used=call.get("model", "unknown"),
                        duration_ms=call.get("duration_ms", 0),
                        success=call.get("success", True),
                        error_message=call.get("error") if not call.get("success", True) else None
                    ))
                
                # Update summary if improved
                if processed_feedback.improved_summary:
                    result.document_summary = processed_feedback.improved_summary
                    result.status = SummarizationWorkflowStatus.IMPROVING
                    
                    audit_trail.append(self._create_audit_entry(
                        step="quality_review",
                        agent="feedback_agent",
                        operation="summary_improvement",
                        details={
                            "improvement_made": True,
                            "new_confidence": processed_feedback.improved_summary.confidence_score,
                            "improvement_areas": getattr(processed_feedback, 'improvement_areas', [])
                        },
                        confidence_score=processed_feedback.improved_summary.confidence_score
                    ))
                
                workflow_trace[-1]["completed_at"] = datetime.now().isoformat()
                workflow_trace[-1]["quality_score"] = processed_feedback.feedback_report.overall_score if processed_feedback.feedback_report else 0.7
                
                audit_trail.append(self._create_audit_entry(
                    step="quality_review",
                    agent="feedback_agent",
                    operation="quality_assessment_complete",
                    details={
                        "overall_quality_score": processed_feedback.feedback_report.overall_score if processed_feedback.feedback_report else 0.7,
                        "feedback_provided": True,
                        "improvement_made": processed_feedback.improved_summary is not None,
                        "llm_calls_made": len(feedback_llm_calls)
                    },
                    start_time=step_start,
                    end_time=step_end,
                    confidence_score=processed_feedback.feedback_report.overall_score if processed_feedback.feedback_report else 0.7
                ))
            
            # Step 6: Finalize result
            result.status = SummarizationWorkflowStatus.COMPLETED
            result.confidence_score = result.document_summary.confidence_score if result.document_summary else 0.0
            result.completed_at = datetime.now().isoformat()
            result.processing_time = (datetime.now() - start_time).total_seconds()
            
            self.logger.info(f"Summarization completed for {request.filename} in {result.processing_time:.2f}s")
            
        except Exception as e:
            self.logger.error(f"Summarization workflow failed for {request.filename}: {e}")
            result.status = SummarizationWorkflowStatus.FAILED
            result.error_message = str(e)
            result.completed_at = datetime.now().isoformat()
            result.processing_time = (datetime.now() - start_time).total_seconds()
            
            # Audit: Error occurred
            audit_trail.append(self._create_audit_entry(
                step="error",
                agent="orchestrator",
                operation="workflow_error",
                details={
                    "error_type": type(e).__name__,
                    "error_message": str(e)
                },
                success=False,
                error_message=str(e)
            ))
            
            workflow_trace.append({
                "step": "error",
                "error": str(e),
                "occurred_at": datetime.now().isoformat()
            })
        
        finally:
            result.workflow_trace = workflow_trace
            result.audit_trail = audit_trail
            
            # Audit: Workflow completion
            audit_trail.append(self._create_audit_entry(
                step="completion",
                agent="orchestrator",
                operation="workflow_complete",
                details={
                    "total_steps": len(workflow_trace),
                    "total_audit_entries": len(audit_trail),
                    "final_status": result.status.value,
                    "processing_time_seconds": result.processing_time
                },
                success=(result.status == SummarizationWorkflowStatus.COMPLETED)
            ))

            # --- Store chunks/embeddings in Redis for session-based retrieval ---
            try:
                session_id = request.metadata.get("session_id")
                self.logger.info(f"session_id: {session_id}")
                self.logger.info(f"result.status: {result.status}")
                self.logger.info(f"result.document_summary: {result.document_summary}")
                if session_id and result.status == SummarizationWorkflowStatus.COMPLETED and result.document_summary and self.session_manager and getattr(self.session_manager, 'redis', None):
                    chunk_texts = []
                    chunk_embeddings = []
                    openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
                    # 1. Chunk and embed raw document (BATCHED)
                    if document_text:
                        raw_chunks, raw_metadata = self.chunk_text(document_text)
                        self.logger.info(f"Raw doc chunk count: {len(raw_chunks)}")
                        # Batching logic for embeddings
                        raw_embeddings = self.batch_create_embeddings(openai_client, raw_chunks)
                        chunk_texts.extend(raw_chunks)
                        chunk_embeddings.extend(raw_embeddings)
                        all_metadata = raw_metadata.copy()
                    else:
                        all_metadata = []
                    # 2. Chunk and embed executive summary (BATCHED)
                    exec_summary = getattr(processed_summary.generated_summary, 'executive_summary', None) if getattr(processed_summary, 'generated_summary', None) else None
                    if exec_summary:
                        try:
                            exec_chunks, exec_metadata = self.chunk_text(exec_summary)
                            self.logger.info(f"Executive summary chunk count: {len(exec_chunks)}")
                            exec_embeddings = self.batch_create_embeddings(openai_client, exec_chunks)
                            chunk_texts.extend(exec_chunks)
                            chunk_embeddings.extend(exec_embeddings)
                            all_metadata.extend(exec_metadata)
                        except Exception as e:
                            self.logger.error(f"Chunking error for exec summary: {e}")
                    # 3. Chunk and embed summary sections (BATCHED)
                    summary_sections = getattr(getattr(processed_summary, 'generated_summary', None), 'summary_sections', [])
                    if summary_sections:
                        for idx, section in enumerate(summary_sections):
                            try:
                                section_chunks, section_metadata = self.chunk_text(getattr(section, 'text', ''))
                                self.logger.info(f"Section {idx} chunk count: {len(section_chunks)}")
                                section_embeddings = self.batch_create_embeddings(openai_client, section_chunks)
                                chunk_texts.extend(section_chunks)
                                chunk_embeddings.extend(section_embeddings)
                                all_metadata.extend(section_metadata)
                            except Exception as e:
                                self.logger.error(f"Chunking error for section {idx}: {e}")
                    self.logger.info(f"Before storage: chunk_texts={len(chunk_texts)}, chunk_embeddings={len(chunk_embeddings)}")
                    self.logger.info(f"Sample chunk_texts: {chunk_texts[:2]}")
                    self.logger.info(f"Sample chunk_embeddings: {[e[:5] if e else [] for e in chunk_embeddings[:2]]}")
                    # Defensive: Only store if we have at least one chunk
                    if chunk_texts and chunk_embeddings and len(chunk_texts) == len(chunk_embeddings):
                        try:
                            # Ensure Redis connection before storing
                            if not self.session_manager.redis:
                                self.logger.warning("Redis connection not available, attempting to reconnect...")
                                await self.session_manager.connect()
                                self.logger.info(f"Redis reconnected successfully")
                            
                            await self.session_manager.store_doc_chunks(session_id, chunk_embeddings, chunk_texts, all_metadata)
                            self.logger.info(f"Successfully stored {len(chunk_texts)} chunks for session {session_id}")
                                
                        except Exception as e:
                            import traceback
                            self.logger.error(f"Exception during chunk storage: {e}\n{traceback.format_exc()}")
                    else:
                        self.logger.warning(f"Skipping storage: chunk_texts={len(chunk_texts)}, chunk_embeddings={len(chunk_embeddings)}")
            except Exception as e:
                import traceback
                self.logger.error(f"[SESSION STORAGE] Failed to store chunks in Redis for session {session_id}: {e}\n{traceback.format_exc()}")
        
        return result
    
    def _extract_text_from_pdf(self, pdf_content: bytes) -> str:
        """Extract text content from PDF bytes using the extraction agent"""
        try:
            # Use the existing extraction agent
            extraction_state = ExtractionState(
                agent_name="extraction_agent",
                input_data={
                    "documents": [{
                        "content": pdf_content,
                        "metadata": {"filename": "temp_document.pdf"}
                    }]
                }
            )
            
            # Process with extraction agent
            processed_extraction = self.extraction_agent.process(extraction_state)
            
            if hasattr(processed_extraction, 'extracted_contents') and processed_extraction.extracted_contents:
                # Get the extracted text from the first document
                extracted_content = processed_extraction.extracted_contents[0]
                full_text = extracted_content.text
                
                if len(full_text.strip()) < 100:
                    raise ValueError("Insufficient text extracted from PDF")
                
                self.logger.info(f"Extracted {len(full_text)} characters using extraction agent")
                return full_text
            else:
                raise ValueError("No content extracted from PDF by extraction agent")
            
        except Exception as e:
            self.logger.error(f"Extraction agent failed, falling back to PyPDF2: {e}")
            # Fallback to PyPDF2 if extraction agent fails
            try:
                pdf_stream = BytesIO(pdf_content)
                pdf_reader = PyPDF2.PdfReader(pdf_stream)
                
                text_content = []
                for page_num in range(len(pdf_reader.pages)):
                    page = pdf_reader.pages[page_num]
                    text_content.append(page.extract_text())
                
                full_text = "\n".join(text_content)
                
                if len(full_text.strip()) < 100:
                    raise ValueError("Insufficient text extracted from PDF")
                
                self.logger.info(f"Extracted {len(full_text)} characters using PyPDF2 fallback")
                return full_text
                
            except Exception as e2:
                self.logger.error(f"PyPDF2 fallback also failed: {e2}")
                raise ValueError(f"Could not extract text from PDF: {e2}")
    
    def _classify_document(self, text_content: str, filename: str) -> str:
        """Classify the document type based on content and filename"""
        try:
            # Use enhanced processor's annotation method which includes classification
            annotation = self.document_processor.annotate_document(text_content, filename)
            document_type = annotation.document_type.value if hasattr(annotation.document_type, 'value') else str(annotation.document_type)
            
            # Log classification details
            self.logger.info(f"Document classified as: {document_type} with confidence: {annotation.confidence:.2f}")
            return document_type
            
        except Exception as e:
            self.logger.warning(f"Document classification failed: {e}")
            # Fallback: Simple pattern-based classification
            return self._fallback_classification(text_content, filename)
    
    def _fallback_classification(self, text_content: str, filename: str) -> str:
        """Fallback classification using simple pattern matching"""
        text_lower = text_content.lower()
        filename_lower = filename.lower()
        
        # Term sheet patterns
        if any(pattern in text_lower for pattern in ["term sheet", "investment terms", "series", "valuation", "liquidation preference"]):
            return "term_sheet"
        
        # Credit agreement patterns  
        if any(pattern in text_lower for pattern in ["credit agreement", "loan agreement", "facility", "borrower", "lender"]):
            return "credit_agreement"
        
        # Contract patterns
        if any(pattern in text_lower for pattern in ["agreement", "contract", "whereas", "party", "parties"]):
            return "contract"
        
        # Filename-based classification
        if any(pattern in filename_lower for pattern in ["term", "sheet", "investment"]):
            return "term_sheet"
        if any(pattern in filename_lower for pattern in ["credit", "loan", "facility"]):
            return "credit_agreement"
        if any(pattern in filename_lower for pattern in ["contract", "agreement"]):
            return "contract"
        
        return "general"
    
    def _generate_request_id(self) -> str:
        """Generate a unique request ID"""
        import uuid
        return str(uuid.uuid4())[:8]
    
    def get_workflow_status(self, request_id: str) -> Optional[SummarizationResult]:
        """Get the status of a workflow"""
        return self.active_workflows.get(request_id)
    
    def list_active_workflows(self) -> List[SummarizationResult]:
        """List all active workflows"""
        return list(self.active_workflows.values())
    
    def cleanup_completed_workflows(self, max_age_hours: int = 24):
        """Clean up completed workflows older than specified hours"""
        current_time = datetime.now()
        to_remove = []
        
        for request_id, result in self.active_workflows.items():
            if result.completed_at:
                completed_time = datetime.fromisoformat(result.completed_at)
                age_hours = (current_time - completed_time).total_seconds() / 3600
                
                if age_hours > max_age_hours:
                    to_remove.append(request_id)
        
        for request_id in to_remove:
            del self.active_workflows[request_id]
        
        self.logger.info(f"Cleaned up {len(to_remove)} completed workflows")
    
    def get_orchestrator_stats(self) -> Dict[str, Any]:
        """Get orchestrator statistics"""
        total_workflows = len(self.active_workflows)
        completed = sum(1 for r in self.active_workflows.values() 
                       if r.status == SummarizationWorkflowStatus.COMPLETED)
        failed = sum(1 for r in self.active_workflows.values() 
                    if r.status == SummarizationWorkflowStatus.FAILED)
        in_progress = total_workflows - completed - failed
        
        # Calculate average processing time for completed workflows
        completed_workflows = [r for r in self.active_workflows.values() 
                             if r.status == SummarizationWorkflowStatus.COMPLETED]
        avg_processing_time = (sum(r.processing_time for r in completed_workflows) / 
                             len(completed_workflows)) if completed_workflows else 0
        
        # Calculate average confidence score
        avg_confidence = (sum(r.confidence_score for r in completed_workflows) / 
                         len(completed_workflows)) if completed_workflows else 0
        
        return {
            "total_workflows": total_workflows,
            "completed": completed,
            "failed": failed,
            "in_progress": in_progress,
            "success_rate": completed / total_workflows if total_workflows > 0 else 0,
            "average_processing_time": avg_processing_time,
            "average_confidence_score": avg_confidence,
            "agent_status": {
                "extraction_agent": "active",
                "summarization_agent": "active", 
                "feedback_agent": "active"
            }
        } 

    def chunk_text(self, text: str, chunk_size: int = 3, overlap: int = 1) -> tuple[list[str], list[dict]]:
        global _NLP
        if _NLP is None:
            raise ImportError("spaCy is not available. Please install and download the model.")
        import re
        encoding = tiktoken.get_encoding('cl100k_base')
        section_pattern = re.compile(r'^(KEY CLAUSES|RISK ANALYSIS|Clause \d+|Term \d+|EXECUTIVE SUMMARY|SUMMARY|FINANCIAL TERMS|RECOMMENDATIONS)', re.MULTILINE)
        sections = []
        section_titles = []
        last = 0
        for match in section_pattern.finditer(text):
            if match.start() > last:
                sections.append(text[last:match.start()])
                section_titles.append(text[last:match.start()].strip().split('\n')[0])
            last = match.start()
        if last < len(text):
            sections.append(text[last:])
            section_titles.append(text[last:].strip().split('\n')[0])
        chunks = []
        chunk_metadata: list[dict] = []
        for sec_idx, section in enumerate(sections):
            doc = _NLP(section)
            sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
            i = 0
            while i < len(sentences):
                chunk_sents = sentences[i:i+chunk_size]
                chunk_text = " ".join(chunk_sents)
                if chunk_text:
                    chunks.append(chunk_text)
                    chunk_metadata.append({
                        "section_title": section_titles[sec_idx],
                        "section_index": sec_idx,
                        "sentence_start": i,
                        "sentence_end": i+len(chunk_sents)-1
                    })
                i += chunk_size - overlap if (chunk_size - overlap) > 0 else 1
        return chunks, chunk_metadata

    def batch_create_embeddings(self, openai_client, chunk_texts, batch_size=16, max_tokens_per_batch=32768, model="text-embedding-3-small", dimensions=384):
        encoding = tiktoken.get_encoding("cl100k_base")
        batches = []
        current_batch = []
        current_tokens = 0
        for chunk in chunk_texts:
            tokens = len(encoding.encode(chunk))
            if tokens > 8192:
                embedding_batch_logger.warning(f"Chunk exceeds max tokens per input: {tokens} tokens. Skipping chunk.")
                continue
            if len(current_batch) >= batch_size or (current_tokens + tokens > max_tokens_per_batch):
                batches.append(current_batch)
                current_batch = []
                current_tokens = 0
            current_batch.append(chunk)
            current_tokens += tokens
        if current_batch:
            batches.append(current_batch)
        all_embeddings = []
        for i, batch in enumerate(batches):
            batch_tokens = sum(len(encoding.encode(c)) for c in batch)
            start_time = time.time()
            try:
                response = openai_client.embeddings.create(
                    input=batch,
                    model=model,
                    dimensions=dimensions
                )
                batch_embeddings = [item.embedding for item in response.data]
                all_embeddings.extend(batch_embeddings)
                elapsed = time.time() - start_time
                embedding_batch_logger.info(f"Batch {i+1}: {len(batch)} chunks, {batch_tokens} tokens, {elapsed:.2f}s elapsed.")
            except Exception as e:
                embedding_batch_logger.error(f"Batch {i+1} failed: {e}")
        return all_embeddings

# Add a logger for chunk storage
chunk_logger = logging.getLogger("embedding_chunks")
chunk_log_handler = logging.FileHandler("embedding_chunks.log")
chunk_log_handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
chunk_logger.addHandler(chunk_log_handler)
chunk_logger.setLevel(logging.INFO)
