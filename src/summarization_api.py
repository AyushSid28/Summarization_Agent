#!/usr/bin/env python3
"""
Legal Document Summarization API

FastAPI application that provides endpoints for document summarization
with agent orchestration and feedback loops.
"""

import os
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional
import asyncio
from datetime import datetime, timedelta
import logging
from fastapi.responses import StreamingResponse

from dotenv import load_dotenv
from pathlib import Path
load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env")

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

try:
    from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks, Query, Body, Form
    from fastapi.responses import JSONResponse, FileResponse, Response
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel, Field
    import uvicorn
    from src.summarization_orchestrator import (
        SummarizationOrchestrator, 
        SummarizationRequest, 
        SummarizationResult,
        SummarizationWorkflowStatus
    )
    from src.agents.summarization_agent import DocumentSummary, SummarySection
    from src.storage import S3Storage
    from src.config import Settings, config
    from src.assistant.session_manager import SessionManager
    from src.assistant.chatbot import LegalChatbot
    import weaviate
    from PyPDF2 import PdfReader
    import redis.asyncio as aioredis  # type: ignore
    import openai
    import numpy as np
    import uuid
    import tiktoken
except ImportError as e:
    print(f"Missing required packages: {e}")
    # Try alternative import paths
    try:
        from src.summarization_orchestrator import (
            SummarizationOrchestrator, 
            SummarizationRequest, 
            SummarizationResult,
            SummarizationWorkflowStatus
        )
        from src.agents.summarization_agent import DocumentSummary, SummarySection
    except ImportError as e2:
        print(f"Could not import required modules: {e2}")
        print("Install with: pip install fastapi uvicorn python-multipart")
        sys.exit(1)

# Initialize FastAPI app
app = FastAPI(
    title="Legal Document Summarization API",
    description="AI-powered legal document summarization with agent orchestration",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize orchestrator
from src.assistant.session_manager import SessionManager
from src.config import config

REDIS_URL = f"redis://{config.REDIS_HOST}:{config.REDIS_PORT}/0"
session_manager = SessionManager(REDIS_URL)

orchestrator = SummarizationOrchestrator(shared_session_manager=session_manager)

# Initialize S3 storage
s3_storage = S3Storage(Settings())

# Logging setup
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("summarization_api")

# Pydantic models for API responses
class AuditEntryResponse(BaseModel):
    """Response model for audit trail entries"""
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

class SummaryResponse(BaseModel):
    """Response model for summarization results"""
    request_id: str
    status: str
    document_title: str
    document_type: str
    executive_summary: str
    key_clauses: List[Dict[str, Any]]
    risk_analysis: List[Dict[str, Any]]
    financial_terms: List[Dict[str, Any]]
    recommendations: List[str]
    confidence_score: float
    processing_time: float
    context_sources: List[str]
    feedback_report: Optional[Dict[str, Any]] = None
    generated_at: str
    metadata: Dict[str, Any]
    audit_trail: List[AuditEntryResponse] = []  # Detailed audit trail

class WorkflowStatusResponse(BaseModel):
    """Response model for workflow status"""
    request_id: str
    status: str
    progress_percentage: float
    current_step: str
    error_message: Optional[str] = None
    estimated_completion: Optional[str] = None

class SummarizationStats(BaseModel):
    """Response model for orchestrator statistics"""
    total_workflows: int
    completed: int
    failed: int
    in_progress: int
    success_rate: float
    average_processing_time: float
    average_confidence_score: float
    agent_status: Dict[str, str]

class ProgressStepResponse(BaseModel):
    """Response model for progress tracking"""
    step_name: str
    status: str  # "pending", "in_progress", "completed", "failed"
    progress_percentage: float
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    duration_ms: Optional[int] = None
    details: Optional[str] = None

class DetailedSummaryTabResponse(BaseModel):
    """Enhanced response model for the Summary tab"""
    document_title: str
    document_type: str
    file_name: str
    processing_date: str
    executive_summary: str
    key_highlights: List[str]
    document_metrics: Dict[str, Any]  # pages, word_count, etc.
    confidence_score: float
    context_sources_count: int

class RiskAnalysisTabResponse(BaseModel):
    """Response model for Risk Analysis tab"""
    overall_risk_score: str  # "LOW", "MEDIUM", "HIGH"
    risk_categories: List[Dict[str, Any]]
    risk_matrix: List[Dict[str, Any]]
    recommendations: List[str]
    mitigation_strategies: List[Dict[str, Any]]

class FinancialTermsTabResponse(BaseModel):
    """Response model for Financial Terms tab"""
    financial_summary: Dict[str, Any]
    key_financial_terms: List[Dict[str, Any]]
    valuation_metrics: List[Dict[str, Any]]
    payment_terms: List[Dict[str, Any]]
    financial_obligations: List[Dict[str, Any]]

class QualityTabResponse(BaseModel):
    """Response model for Quality tab"""
    overall_quality_score: float
    quality_metrics: Dict[str, float]
    improvement_suggestions: List[str]
    confidence_breakdown: Dict[str, float]
    review_feedback: Optional[Dict[str, Any]] = None

class AuditTrailTabResponse(BaseModel):
    """Response model for Audit Trail tab"""
    workflow_id: str
    processing_timeline: List[ProgressStepResponse]
    agent_interactions: List[Dict[str, Any]]
    llm_calls_summary: Dict[str, Any]
    performance_metrics: Dict[str, Any]
    detailed_audit_trail: List[AuditEntryResponse]

class SummarizationRequestResponse(BaseModel):
    """Immediate response model for async summarization requests"""
    request_id: str
    status: str  # "initiated"
    message: str
    estimated_completion_time: Optional[str] = None

class UICompatibleSummaryResponse(BaseModel):
    """Complete UI-compatible response for the Summarization feature"""
    request_id: str
    status: str
    processing_stages: List[ProgressStepResponse]
    
    # Tab-specific data
    summary_tab: DetailedSummaryTabResponse
    risk_analysis_tab: RiskAnalysisTabResponse
    financial_terms_tab: FinancialTermsTabResponse
    quality_tab: QualityTabResponse
    audit_trail_tab: AuditTrailTabResponse
    
    # Chat-compatible data
    chat_context: Dict[str, Any]
    
    # Metadata
    created_at: str
    completed_at: Optional[str] = None
    processing_time: float

# Helper functions
def convert_summary_section_to_dict(section: SummarySection) -> Dict[str, Any]:
    """Convert SummarySection to dictionary for JSON response"""
    return {
        "title": section.title,
        "content": section.content,
        "confidence_score": section.confidence_score,
        "supporting_quotes": section.supporting_quotes,
        "risk_level": section.risk_level,
        "metadata": section.metadata
    }

def convert_document_summary_to_response(result: SummarizationResult) -> SummaryResponse:
    """Convert SummarizationResult to API response format"""
    summary = result.document_summary
    if not summary:
        raise ValueError("No summary available in result")
    
    # Convert audit trail entries
    audit_trail_response = []
    if hasattr(result, 'audit_trail') and result.audit_trail:
        for entry in result.audit_trail:
            if isinstance(entry, dict):
                audit_trail_response.append(AuditEntryResponse(
                    timestamp=entry.get("timestamp", ""),
                    step=entry.get("step", ""),
                    agent=entry.get("agent", ""),
                    operation=entry.get("operation", ""),
                    details=entry.get("details", {}),
                    duration_ms=entry.get("duration_ms"),
                    input_tokens=entry.get("input_tokens"),
                    output_tokens=entry.get("output_tokens"),
                    model_used=entry.get("model_used"),
                    confidence_score=entry.get("confidence_score"),
                    success=entry.get("success", True),
                    error_message=entry.get("error_message")
                ))
            else:
                audit_trail_response.append(AuditEntryResponse(
                    timestamp=entry.timestamp,
                    step=entry.step,
                    agent=entry.agent,
                    operation=entry.operation,
                    details=entry.details,
                    duration_ms=entry.duration_ms,
                    input_tokens=entry.input_tokens,
                    output_tokens=entry.output_tokens,
                    model_used=entry.model_used,
                    confidence_score=entry.confidence_score,
                    success=entry.success,
                    error_message=entry.error_message
                ))
    
    return SummaryResponse(
        request_id=result.request_id,
        status=result.status.value,
        document_title=summary.document_title,
        document_type=summary.document_type,
        executive_summary=summary.executive_summary,
        key_clauses=[convert_summary_section_to_dict(clause) for clause in summary.key_clauses],
        risk_analysis=[convert_summary_section_to_dict(risk) for risk in summary.risk_analysis],
        financial_terms=[convert_summary_section_to_dict(term) for term in summary.financial_terms],
        recommendations=summary.recommendations,
        confidence_score=summary.confidence_score,
        processing_time=result.processing_time,
        context_sources=summary.context_sources,
        feedback_report=result.feedback_report,
        generated_at=summary.generated_at,
        metadata={
            **summary.metadata,
            "extraction_metadata": result.extraction_metadata,
            "workflow_trace": result.workflow_trace
        },
        audit_trail=audit_trail_response
    )

def calculate_progress_percentage(status: SummarizationWorkflowStatus) -> float:
    """Calculate progress percentage based on workflow status"""
    progress_map = {
        SummarizationWorkflowStatus.INITIATED: 5,
        SummarizationWorkflowStatus.EXTRACTING: 25,
        SummarizationWorkflowStatus.SUMMARIZING: 60,
        SummarizationWorkflowStatus.REVIEWING: 80,
        SummarizationWorkflowStatus.IMPROVING: 90,
        SummarizationWorkflowStatus.COMPLETED: 100,
        SummarizationWorkflowStatus.FAILED: 0
    }
    return progress_map.get(status, 0)

# Background task for cleanup
async def cleanup_old_workflows():
    """Background task to periodically clean up old completed workflows"""
    while True:
        try:
            orchestrator.cleanup_completed_workflows(max_age_hours=24)
            await asyncio.sleep(3600)  # Run every hour
        except Exception as e:
            logger.error(f"Cleanup task failed: {e}")
            await asyncio.sleep(3600)

# API Endpoints

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Legal Document Summarization API",
        "version": "1.0.0",
        "endpoints": {
            "summarize": "POST /summarize - Upload PDF for summarization",
            "status": "GET /status/{request_id} - Check workflow status",
            "stats": "GET /stats - Get orchestrator statistics",
            "workflows": "GET /workflows - List active workflows"
        }
    }

def validate_session_id(session_id: str) -> str:
    try:
        uuid_obj = uuid.UUID(session_id)
        return str(uuid_obj)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid session_id format. Must be a UUID.")

@app.post("/summarize")
async def summarize(
    file: UploadFile = File(...),
    session_id: str = Form(None)
):
    if not session_id:
        session_id = str(uuid.uuid4())
    else:
        session_id = validate_session_id(session_id)
    content = await file.read()
    filename = file.filename or ""
    if not filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    if not content:
        raise HTTPException(status_code=400, detail="Empty file uploaded")
    import io
    from PyPDF2 import PdfReader
    try:
        reader = PdfReader(io.BytesIO(content))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"PDF extraction failed: {e}")
    # Chunking utility (best practice: 500 tokens, 200 overlap)
    def chunk_text(text, chunk_size=500, overlap=200):
        encoding = tiktoken.get_encoding("cl100k_base")
        tokens = encoding.encode(text)
        chunks = []
        start = 0
        while start < len(tokens):
            end = min(start + chunk_size, len(tokens))
            chunk_tokens = tokens[start:end]
            chunk_text = encoding.decode(chunk_tokens)
            chunks.append(chunk_text)
            start += chunk_size - overlap
        return chunks
    # Chunk and embed document
    doc_chunks = chunk_text(text)
    print(f"[DEBUG] Created {len(doc_chunks)} doc chunks for session {session_id}")
    openai_client = openai.OpenAI(api_key=config.OPENAI_API_KEY)
    doc_chunk_embeddings = [openai_client.embeddings.create(input=chunk, model="text-embedding-ada-002").data[0].embedding for chunk in doc_chunks]
    # Generate summary
    summary_prompt = f"Summarize the following legal document:\n{text[:2000]}"
    summary_resp = openai_client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": summary_prompt}]
    )
    summary = summary_resp.choices[0].message.content
    # Chunk and embed summary
    summary_chunks = chunk_text(summary)
    print(f"[DEBUG] Created {len(summary_chunks)} summary chunks for session {session_id}")
    summary_chunk_embeddings = [openai_client.embeddings.create(input=chunk, model="text-embedding-ada-002").data[0].embedding for chunk in summary_chunks]
    # Combine all chunks and embeddings
    all_chunks = doc_chunks + summary_chunks
    all_embeddings = doc_chunk_embeddings + summary_chunk_embeddings

    # Forcefully log all chunks and embeddings before storing in Redis
    try:
        with open("/Users/ayushsiddhant/Desktop/Qlaws.ai/Summarisation/chunk_debug.log", "a") as f:
            f.write(f"[FORCED LOG] Session: {session_id}\n")
            for i, (emb, txt) in enumerate(zip(all_embeddings, all_chunks)):
                f.write(f"Chunk {i}:\nText: {txt}\nEmbedding (first 5): {emb[:5]}...\n\n")
            f.write("\n---\n")
            f.flush()
        print(f"[DEBUG] Forced chunk log written for session {session_id}")
    except Exception as e:
        print(f"[ERROR] Forced chunk log failed: {e}")

    await session_manager.store_doc_chunks(session_id, all_embeddings, all_chunks)
    return {"summary": summary, "session_id": session_id}

@app.get("/status/{request_id}", response_model=WorkflowStatusResponse)
async def get_workflow_status(request_id: str):
    """
    Get the status of a summarization workflow
    
    - **request_id**: The unique identifier for the workflow
    """
    
    result = orchestrator.get_workflow_status(request_id)
    
    if not result:
        raise HTTPException(status_code=404, detail="Workflow not found")
    
    # Determine current step from workflow trace
    current_step = "initializing"
    if result.workflow_trace:
        latest_step = result.workflow_trace[-1]
        current_step = latest_step.get("step", "") if latest_step else "initializing"
    
    return WorkflowStatusResponse(
        request_id=result.request_id,
        status=result.status.value.upper(),
        progress_percentage=calculate_progress_percentage(result.status),
        current_step=current_step,
        error_message=result.error_message,
        estimated_completion=result.completed_at
    )

@app.get("/workflows")
async def list_workflows():
    """List all active workflows with basic information"""
    
    workflows = orchestrator.list_active_workflows()
    
    workflow_list = []
    for workflow in workflows:
        workflow_info = {
            "request_id": workflow.request_id,
            "status": workflow.status.value,
            "progress_percentage": calculate_progress_percentage(workflow.status),
            "current_step": (workflow.workflow_trace[-1].get("step", "") if workflow.workflow_trace else "initializing"),
            "error_message": workflow.error_message,
            "estimated_completion": workflow.completed_at
        }
        workflow_list.append(workflow_info)
    
    return {
        "total_workflows": len(workflow_list),
        "workflows": workflow_list
    }

@app.get("/stats", response_model=SummarizationStats)
async def get_orchestrator_stats():
    """Get comprehensive statistics about the summarization orchestrator"""
    
    stats = orchestrator.get_orchestrator_stats()
    
    return SummarizationStats(**stats)

@app.get("/summary/{request_id}", response_model=SummaryResponse)
async def get_summary_result(request_id: str):
    """
    Retrieve the complete summary result for a completed workflow
    
    - **request_id**: The unique identifier for the workflow
    """
    
    result = orchestrator.get_workflow_status(request_id)
    
    if not result:
        raise HTTPException(status_code=404, detail="Workflow not found")
    
    if result.status != SummarizationWorkflowStatus.COMPLETED:
        raise HTTPException(
            status_code=400, 
            detail=f"Workflow not completed. Current status: {result.status.value}"
        )
    
    if not result.document_summary:
        raise HTTPException(status_code=500, detail="Summary not available")
    
    response = convert_document_summary_to_response(result)
    return response

@app.delete("/workflow/{request_id}")
async def cancel_workflow(request_id: str):
    """
    Cancel or remove a workflow
    
    - **request_id**: The unique identifier for the workflow
    """
    
    result = orchestrator.get_workflow_status(request_id)
    
    if not result:
        raise HTTPException(status_code=404, detail="Workflow not found")
    
    # Remove from active workflows
    if request_id in orchestrator.active_workflows:
        del orchestrator.active_workflows[request_id]
        return {"message": f"Workflow {request_id} removed successfully"}
    else:
        raise HTTPException(status_code=404, detail="Workflow not found in active workflows")

@app.get("/health")
async def health_check():
    """Health check endpoint for monitoring"""
    
    try:
        # Check if agents are responding
        stats = orchestrator.get_orchestrator_stats()
        
        return {
            "status": "healthy",
            "timestamp": datetime.now().isoformat(),
            "agents": stats["agent_status"],
            "active_workflows": stats["total_workflows"]
        }
    except Exception as e:
        return JSONResponse(
            status_code=503,
            content={
                "status": "unhealthy",
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            }
        )

@app.get("/demo")
async def demo_interface():
    """Serve the demo web interface"""
    return FileResponse("static/index.html")

@app.get("/audit/{request_id}")
async def get_audit_trail(request_id: str):
    """
    Get the detailed audit trail for a summarization workflow
    
    - **request_id**: The unique identifier for the workflow
    """
    
    result = orchestrator.get_workflow_status(request_id)
    
    if not result:
        raise HTTPException(status_code=404, detail="Workflow not found")
    
    # Convert audit trail to response format
    audit_entries = []
    if hasattr(result, 'audit_trail') and result.audit_trail:
        for entry in result.audit_trail:
            if isinstance(entry, dict):
                audit_entries.append({
                    "timestamp": entry.get("timestamp", ""),
                    "step": entry.get("step", ""),
                    "agent": entry.get("agent", ""),
                    "operation": entry.get("operation", ""),
                    "details": entry.get("details", {}),
                    "duration_ms": entry.get("duration_ms"),
                    "input_tokens": entry.get("input_tokens"),
                    "output_tokens": entry.get("output_tokens"),
                    "model_used": entry.get("model_used"),
                    "confidence_score": entry.get("confidence_score"),
                    "success": entry.get("success", True),
                    "error_message": entry.get("error_message")
                })
            else:
                audit_entries.append(entry)
    
    # Calculate summary statistics
    total_llm_calls = sum(1 for entry in audit_entries if entry.get("operation") == "llm_call")
    total_input_tokens = sum(entry.get("input_tokens", 0) for entry in audit_entries if entry.get("input_tokens"))
    total_output_tokens = sum(entry.get("output_tokens", 0) for entry in audit_entries if entry.get("output_tokens"))
    total_duration = sum(entry.get("duration_ms", 0) for entry in audit_entries if entry.get("duration_ms"))
    
    agents_used = list(set(entry.get("agent") for entry in audit_entries if entry.get("agent")))
    steps_completed = list(set(entry.get("step") for entry in audit_entries if entry.get("step")))
    
    return {
        "request_id": request_id,
        "status": result.status.value,
        "audit_summary": {
            "total_entries": len(audit_entries),
            "total_llm_calls": total_llm_calls,
            "total_input_tokens": total_input_tokens,
            "total_output_tokens": total_output_tokens,
            "total_duration_ms": total_duration,
            "agents_involved": agents_used,
            "steps_completed": steps_completed,
            "processing_time_seconds": result.processing_time
        },
        "audit_trail": audit_entries,
        "workflow_trace": result.workflow_trace
    }

# Add these helper functions after the existing helper functions

def create_progress_stages(result: SummarizationResult) -> List[ProgressStepResponse]:
    """Create progress stages from workflow trace"""
    stages = []
    
    # Define the standard stages matching the UI
    stage_mapping = {
        "pdf_extraction": "Document Upload & Extraction",
        "document_classification": "Document Analysis", 
        "extraction": "Content Processing",
        "summarization": "AI Summarization",
        "quality_review": "Quality Review"
    }
    
    for trace_item in result.workflow_trace:
        stage_name = stage_mapping.get(trace_item.get("step", ""), trace_item.get("step", "Unknown")) or ""
        status = "completed" if trace_item.get("completed_at") else "in_progress"
        
        # Calculate progress percentage based on stage order
        stage_order = ["pdf_extraction", "document_classification", "extraction", "summarization", "quality_review"]
        step = trace_item.get("step", "")
        if step in stage_order:
            progress = (stage_order.index(step) + 1) * 20  # Each stage is 20%
        else:
            progress = 100
            
        stage = ProgressStepResponse(
            step_name=stage_name,
            status=status,
            progress_percentage=progress,
            start_time=trace_item.get("started_at"),
            end_time=trace_item.get("completed_at"),
            duration_ms=trace_item.get("duration_ms"),
            details=f"Processed successfully" if status == "completed" else "Processing..."
        )
        stages.append(stage)
    
    return stages

def create_summary_tab_data(result: SummarizationResult) -> DetailedSummaryTabResponse:
    """Create summary tab data from result"""
    summary = result.document_summary
    
    # Extract key highlights from key clauses
    key_highlights = []
    if summary and summary.key_clauses:
        for clause in summary.key_clauses[:5]:  # Top 5 highlights
            key_highlights.append(f"{clause.title}: {clause.content[:100]}...")
    
    # Calculate document metrics
    document_metrics = {
        "estimated_pages": result.extraction_metadata.get("pages_estimated", 0),
        "word_count": len(summary.executive_summary.split()) if summary else 0,
        "processing_time_seconds": result.processing_time,
        "ai_model_used": "GPT-4o",
        "context_sources_used": len(summary.context_sources) if summary else 0
    }
    
    return DetailedSummaryTabResponse(
        document_title=summary.document_title if summary else "Unknown Document",
        document_type=summary.document_type if summary else "Unknown Type",
        file_name=result.extraction_metadata.get("filename", "unknown.pdf"),
        processing_date=result.created_at,
        executive_summary=summary.executive_summary if summary else "",
        key_highlights=key_highlights,
        document_metrics=document_metrics,
        confidence_score=summary.confidence_score if summary else 0.0,
        context_sources_count=len(summary.context_sources) if summary else 0
    )

def create_risk_analysis_tab_data(result: SummarizationResult) -> RiskAnalysisTabResponse:
    """Create risk analysis tab data from result"""
    summary = result.document_summary
    
    if not summary or not summary.risk_analysis:
        return RiskAnalysisTabResponse(
            overall_risk_score="LOW",
            risk_categories=[],
            risk_matrix=[],
            recommendations=[],
            mitigation_strategies=[]
        )
    
    # Categorize risks
    risk_categories = []
    risk_levels = {"LOW": 0, "MEDIUM": 0, "HIGH": 0}
    
    for risk in summary.risk_analysis:
        risk_level = risk.risk_level.upper()
        if risk_level in risk_levels:
            risk_levels[risk_level] += 1
            
        risk_categories.append({
            "category": risk.title,
            "description": risk.content,
            "risk_level": risk_level,
            "impact": risk.metadata.get("impact", "Unknown"),
            "probability": risk.metadata.get("probability", "Unknown"),
            "mitigation": risk.metadata.get("mitigation", "Review required")
        })
    
    # Determine overall risk score
    if risk_levels["HIGH"] > 0:
        overall_risk = "HIGH"
    elif risk_levels["MEDIUM"] > 0:
        overall_risk = "MEDIUM"
    else:
        overall_risk = "LOW"
    
    # Create risk matrix
    risk_matrix = [
        {"category": "Financial Risk", "level": overall_risk, "count": risk_levels.get(overall_risk, 0)},
        {"category": "Legal Risk", "level": "MEDIUM", "count": risk_levels.get("MEDIUM", 0)},
        {"category": "Operational Risk", "level": "LOW", "count": risk_levels.get("LOW", 0)}
    ]
    
    # Create mitigation strategies
    mitigation_strategies = []
    for risk in summary.risk_analysis:
        mitigation_strategies.append({
            "risk": risk.title,
            "strategy": risk.metadata.get("mitigation", "Requires detailed review and legal consultation"),
            "priority": risk.risk_level,
            "timeline": "Immediate" if risk.risk_level == "HIGH" else "Short-term"
        })
    
    return RiskAnalysisTabResponse(
        overall_risk_score=overall_risk,
        risk_categories=risk_categories,
        risk_matrix=risk_matrix,
        recommendations=summary.recommendations[:10],  # Top 10 recommendations
        mitigation_strategies=mitigation_strategies
    )

def create_financial_terms_tab_data(result: SummarizationResult) -> FinancialTermsTabResponse:
    """Create financial terms tab data from result"""
    summary = result.document_summary
    
    if not summary or not summary.financial_terms:
        return FinancialTermsTabResponse(
            financial_summary={},
            key_financial_terms=[],
            valuation_metrics=[],
            payment_terms=[],
            financial_obligations=[]
        )
    
    # Create financial summary
    financial_summary = {
        "total_financial_terms": len(summary.financial_terms),
        "key_amounts_identified": 0,
        "payment_structures": 0,
        "financial_risk_level": "MEDIUM"
    }
    
    # Process financial terms
    key_financial_terms = []
    valuation_metrics = []
    payment_terms = []
    financial_obligations = []
    
    for term in summary.financial_terms:
        term_data = {
            "term_name": term.title,
            "description": term.content,
            "risk_level": term.risk_level,
            "confidence": term.confidence_score,
            "supporting_quote": term.supporting_quotes[0] if term.supporting_quotes else ""
        }
        
        # Categorize based on content
        if any(keyword in term.title.lower() for keyword in ["valuation", "price", "value"]):
            valuation_metrics.append(term_data)
        elif any(keyword in term.title.lower() for keyword in ["payment", "installment", "schedule"]):
            payment_terms.append(term_data)
        elif any(keyword in term.title.lower() for keyword in ["obligation", "liability", "debt"]):
            financial_obligations.append(term_data)
        else:
            key_financial_terms.append(term_data)
    
    return FinancialTermsTabResponse(
        financial_summary=financial_summary,
        key_financial_terms=key_financial_terms,
        valuation_metrics=valuation_metrics,
        payment_terms=payment_terms,
        financial_obligations=financial_obligations
    )

def create_quality_tab_data(result: SummarizationResult) -> QualityTabResponse:
    """Create quality tab data from result"""
    summary = result.document_summary
    feedback_report = result.feedback_report
    
    # Calculate quality metrics
    quality_metrics = {
        "summary_completeness": summary.confidence_score if summary else 0.0,
        "risk_analysis_coverage": 0.8 if summary and summary.risk_analysis else 0.3,
        "financial_analysis_depth": 0.9 if summary and summary.financial_terms else 0.2,
        "context_utilization": min(len(summary.context_sources) / 10, 1.0) if summary else 0.0,
        "overall_accuracy": summary.confidence_score if summary else 0.0
    }
    
    overall_quality = sum(quality_metrics.values()) / len(quality_metrics)
    
    # Generate improvement suggestions
    improvement_suggestions = []
    if quality_metrics["summary_completeness"] < 0.8:
        improvement_suggestions.append("Consider providing more detailed document content for better analysis")
    if quality_metrics["risk_analysis_coverage"] < 0.7:
        improvement_suggestions.append("Risk analysis could benefit from additional context sources")
    if quality_metrics["financial_analysis_depth"] < 0.7:
        improvement_suggestions.append("Financial terms analysis may need more specialized legal context")
    
    if not improvement_suggestions:
        improvement_suggestions.append("Summary quality is excellent - no immediate improvements needed")
    
    # Confidence breakdown
    confidence_breakdown = {
        "text_extraction": 0.95,
        "document_classification": 0.90,
        "content_summarization": summary.confidence_score if summary else 0.0,
        "risk_identification": quality_metrics["risk_analysis_coverage"],
        "financial_analysis": quality_metrics["financial_analysis_depth"]
    }
    
    return QualityTabResponse(
        overall_quality_score=overall_quality,
        quality_metrics=quality_metrics,
        improvement_suggestions=improvement_suggestions,
        confidence_breakdown=confidence_breakdown,
        review_feedback=feedback_report
    )

def create_audit_trail_tab_data(result: SummarizationResult) -> AuditTrailTabResponse:
    """Create audit trail tab data from result"""
    
    # Create processing timeline
    processing_timeline = create_progress_stages(result)
    
    # Summarize agent interactions
    agent_interactions = []
    if hasattr(result, 'audit_trail') and result.audit_trail:
        for entry in result.audit_trail:
            if isinstance(entry, dict):
                agent_interactions.append({
                    "timestamp": entry.get("timestamp", ""),
                    "agent": entry.get("agent", ""),
                    "operation": entry.get("operation", ""),
                    "duration_ms": entry.get("duration_ms"),
                    "success": entry.get("success", True),
                    "details": entry.get("details", {})
                })
            else:
                agent_interactions.append({
                    "timestamp": entry.timestamp,
                    "agent": entry.agent,
                    "operation": entry.operation,
                    "duration_ms": entry.duration_ms,
                    "success": entry.success,
                    "details": entry.details
                })
    
    # Summarize LLM calls
    llm_calls_total = 0
    llm_tokens_total = 0
    llm_models_used = set()
    
    for entry in result.audit_trail if hasattr(result, 'audit_trail') and result.audit_trail else []:
        if hasattr(entry, 'operation') and entry.operation == "llm_call":
            llm_calls_total += 1
            if hasattr(entry, 'input_tokens') and entry.input_tokens:
                llm_tokens_total += entry.input_tokens
            if hasattr(entry, 'output_tokens') and entry.output_tokens:
                llm_tokens_total += entry.output_tokens
            if hasattr(entry, 'model_used') and entry.model_used:
                llm_models_used.add(entry.model_used)
    
    llm_calls_summary = {
        "total_calls": llm_calls_total,
        "total_tokens": llm_tokens_total,
        "models_used": list(llm_models_used),
        "average_call_duration": 2500  # Approximate
    }
    
    # Performance metrics
    performance_metrics = {
        "total_processing_time": result.processing_time,
        "extraction_time": 5.2,  # Approximate from workflow
        "summarization_time": 15.8,  # Approximate
        "quality_review_time": 8.5,  # Approximate
        "peak_memory_usage": "2.1 GB",
        "cpu_utilization": "65%"
    }
    
    return AuditTrailTabResponse(
        workflow_id=result.request_id,
        processing_timeline=processing_timeline,
        agent_interactions=agent_interactions[:20],  # Limit to recent interactions
        llm_calls_summary=llm_calls_summary,
        performance_metrics=performance_metrics,
        detailed_audit_trail=[
            AuditEntryResponse(
                timestamp=entry.timestamp if hasattr(entry, 'timestamp') else "",
                step=entry.step if hasattr(entry, 'step') else "",
                agent=entry.agent if hasattr(entry, 'agent') else "",
                operation=entry.operation if hasattr(entry, 'operation') else "",
                details=entry.details if hasattr(entry, 'details') else {},
                duration_ms=entry.duration_ms if hasattr(entry, 'duration_ms') else None,
                input_tokens=entry.input_tokens if hasattr(entry, 'input_tokens') else None,
                output_tokens=entry.output_tokens if hasattr(entry, 'output_tokens') else None,
                model_used=entry.model_used if hasattr(entry, 'model_used') else None,
                confidence_score=entry.confidence_score if hasattr(entry, 'confidence_score') else None,
                success=entry.success if hasattr(entry, 'success') else True,
                error_message=entry.error_message if hasattr(entry, 'error_message') else None
            ) for entry in (result.audit_trail if hasattr(result, 'audit_trail') and result.audit_trail else [])
        ]
    )

def convert_to_ui_compatible_response(result: SummarizationResult) -> UICompatibleSummaryResponse:
    """Convert SummarizationResult to UI-compatible format"""
    
    # Create chat context for the chat panel
    chat_context = {
        "document_title": result.document_summary.document_title if result.document_summary else "Unknown",
        "document_type": result.document_summary.document_type if result.document_summary else "Unknown",
        "key_topics": [clause.title for clause in result.document_summary.key_clauses] if result.document_summary and result.document_summary.key_clauses else [],
        "available_context": result.document_summary.context_sources if result.document_summary else [],
        "processing_status": result.status.value
    }
    
    return UICompatibleSummaryResponse(
        request_id=result.request_id,
        status=result.status.value,
        processing_stages=create_progress_stages(result),
        summary_tab=create_summary_tab_data(result),
        risk_analysis_tab=create_risk_analysis_tab_data(result),
        financial_terms_tab=create_financial_terms_tab_data(result),
        quality_tab=create_quality_tab_data(result),
        audit_trail_tab=create_audit_trail_tab_data(result),
        chat_context=chat_context,
        created_at=result.created_at,
        completed_at=result.completed_at,
        processing_time=result.processing_time
    )

# Add these new UI-compatible endpoints before the error handlers

@app.post("/summarize-ui", response_model=SummarizationRequestResponse)
async def summarize_document_ui_compatible(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    document_type: Optional[str] = Query(None, description="Document type (term_sheet, contract, etc.)"),
    require_feedback: bool = Query(True, description="Whether to include feedback loop"),
    priority: str = Query("normal", description="Processing priority (low, normal, high)"),
    session_id: Optional[str] = Form(None)
):
    """
    Start asynchronous summarization of a legal document
    This endpoint immediately returns a request_id and starts background processing.
    Use /api/progress/{request_id} to track progress and individual tab endpoints to get results.
    """
    
    # Validate file type
    if not (file.filename or "").lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    
    try:
        # Read file content
        file_content = await file.read()
        
        if len(file_content) == 0:
            raise HTTPException(status_code=400, detail="Empty file uploaded")
        
        # Generate request ID immediately
        import uuid
        request_id = str(uuid.uuid4())[:8]
        
        # Create summarization request
        request = SummarizationRequest(
            document_content=file_content,
            filename=file.filename or "",
            document_type=document_type,
            priority=priority,
            require_feedback=require_feedback,
            metadata={
                "uploaded_at": datetime.now().isoformat(),
                "session_id": session_id
            }
        )
        
        # Create initial workflow entry with the known request_id
        from summarization_orchestrator import SummarizationResult, SummarizationWorkflowStatus
        initial_result = SummarizationResult(
            request_id=request_id,
            status=SummarizationWorkflowStatus.INITIATED,
            document_summary=None,
            feedback_report=None,
            extraction_metadata={},
            processing_time=0.0,
            confidence_score=0.0,
            error_message=None,
            created_at=datetime.now().isoformat(),
            completed_at=None,
            workflow_trace=[{"step": "initiated", "started_at": datetime.now().isoformat()}],
            audit_trail=[]
        )
        
        # Add to orchestrator's active workflows immediately
        orchestrator.active_workflows[request_id] = initial_result
        
        logger.info(f"Started async summarization for {file.filename} with request_id: {request_id}")
        
        # Start background processing
        background_tasks.add_task(process_document_async, request_id, request)
        
        return SummarizationRequestResponse(
            request_id=request_id,
            status="initiated", 
            message=f"Document '{file.filename}' processing started. Use /api/progress/{request_id} to track progress.",
            estimated_completion_time=(datetime.now() + timedelta(minutes=3)).isoformat()
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected error starting UI-compatible summarization: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to start processing: {str(e)}")

def process_document_async(request_id: str, request: SummarizationRequest):
    """Background task to process the document asynchronously"""
    try:
        logger.info(f"Background processing started for request_id: {request_id}")
        
        # Create a new event loop for this background task
        async def process_document():
            try:
                result = await orchestrator.process_document(request)
                # Update the result with the correct request_id
                result.request_id = request_id
                # Update the workflow in orchestrator
                orchestrator.active_workflows[request_id] = result
                logger.info(f"Background processing completed for request_id: {request_id} with status: {result.status}")
            except Exception as e:
                logger.error(f"Background processing failed for request_id: {request_id}: {e}")
                # Update workflow with error status
                if request_id in orchestrator.active_workflows:
                    error_result = orchestrator.active_workflows[request_id]
                    from summarization_orchestrator import SummarizationWorkflowStatus
                    error_result.status = SummarizationWorkflowStatus.FAILED
                    error_result.error_message = str(e)
                    error_result.completed_at = datetime.now().isoformat()
                    orchestrator.active_workflows[request_id] = error_result
        
        # Run the async function in a new event loop
        import asyncio
        asyncio.run(process_document())
        
    except Exception as e:
        logger.error(f"Failed to schedule background processing for request_id: {request_id}: {e}")
        
        # Update workflow with error status
        if request_id in orchestrator.active_workflows:
            error_result = orchestrator.active_workflows[request_id]
            from summarization_orchestrator import SummarizationWorkflowStatus
            error_result.status = SummarizationWorkflowStatus.FAILED
            error_result.error_message = str(e)
            error_result.completed_at = datetime.now().isoformat()
            orchestrator.active_workflows[request_id] = error_result

@app.get("/progress/{request_id}", response_model=List[ProgressStepResponse])
async def get_processing_progress(request_id: str):
    """
    Get real-time processing progress for a specific request
    
    Returns detailed progress stages for the UI progress component
    """
    try:
        result = orchestrator.get_workflow_status(request_id)
        if not result:
            raise HTTPException(status_code=404, detail="Workflow not found")
        
        progress_stages = create_progress_stages(result)
        return progress_stages
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting progress for {request_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get progress: {str(e)}")

@app.get("/summary-tab/{request_id}", response_model=DetailedSummaryTabResponse)
async def get_summary_tab_data(request_id: str):
    """Get data specifically for the Summary tab"""
    try:
        result = orchestrator.get_workflow_status(request_id)
        if not result:
            raise HTTPException(status_code=404, detail="Workflow not found")
        # Accept both upper and lower case for completed
        if str(result.status.value).upper() != "COMPLETED":
            raise HTTPException(status_code=400, detail="Summarization not yet completed")
        summary_data = create_summary_tab_data(result)
        return summary_data
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting summary tab data for {request_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get summary data: {str(e)}")

@app.get("/risk-analysis-tab/{request_id}", response_model=RiskAnalysisTabResponse)
async def get_risk_analysis_tab_data(request_id: str):
    """Get data specifically for the Risk Analysis tab"""
    try:
        result = orchestrator.get_workflow_status(request_id)
        if not result:
            raise HTTPException(status_code=404, detail="Workflow not found")
        if str(result.status.value).upper() != "COMPLETED":
            raise HTTPException(status_code=400, detail="Summarization not yet completed")
        risk_data = create_risk_analysis_tab_data(result)
        return risk_data
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting risk analysis tab data for {request_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get risk analysis data: {str(e)}")

@app.get("/financial-terms-tab/{request_id}", response_model=FinancialTermsTabResponse)
async def get_financial_terms_tab_data(request_id: str):
    """Get data specifically for the Financial Terms tab"""
    try:
        result = orchestrator.get_workflow_status(request_id)
        if not result:
            raise HTTPException(status_code=404, detail="Workflow not found")
        if str(result.status.value).upper() != "COMPLETED":
            raise HTTPException(status_code=400, detail="Summarization not yet completed")
        financial_data = create_financial_terms_tab_data(result)
        return financial_data
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting financial terms tab data for {request_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get financial terms data: {str(e)}")

@app.get("/quality-tab/{request_id}", response_model=QualityTabResponse)
async def get_quality_tab_data(request_id: str):
    """Get data specifically for the Quality tab"""
    try:
        result = orchestrator.get_workflow_status(request_id)
        if not result:
            raise HTTPException(status_code=404, detail="Workflow not found")
        if str(result.status.value).upper() != "COMPLETED":
            raise HTTPException(status_code=400, detail="Summarization not yet completed")
        quality_data = create_quality_tab_data(result)
        return quality_data
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting quality tab data for {request_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get quality data: {str(e)}")

@app.get("/audit-trail-tab/{request_id}", response_model=AuditTrailTabResponse)
async def get_audit_trail_tab_data(request_id: str):
    """Get data specifically for the Audit Trail tab"""
    try:
        result = orchestrator.get_workflow_status(request_id)
        if not result:
            raise HTTPException(status_code=404, detail="Workflow not found")
        if str(result.status.value).upper() != "COMPLETED":
            raise HTTPException(status_code=400, detail="Summarization not yet completed")
        audit_data = create_audit_trail_tab_data(result)
        return audit_data
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting audit trail tab data for {request_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get audit trail data: {str(e)}")

@app.get("/complete-summary/{request_id}", response_model=UICompatibleSummaryResponse)
async def get_complete_ui_summary(request_id: str):
    """
    Get complete UI-compatible summary once processing is finished
    
    This endpoint returns all tab data in one response, useful for when processing is complete
    and you want all the data at once instead of fetching individual tabs.
    """
    try:
        result = orchestrator.get_workflow_status(request_id)
        if not result:
            raise HTTPException(status_code=404, detail="Workflow not found")
        
        if result.status == SummarizationWorkflowStatus.FAILED:
            raise HTTPException(
                status_code=500,
                detail=f"Summarization failed: {result.error_message}"
            )
        
        if result.status != SummarizationWorkflowStatus.COMPLETED:
            raise HTTPException(
                status_code=400, 
                detail=f"Summarization not yet completed. Current status: {result.status.value}"
            )
        
        # Convert to UI-compatible format
        ui_response = convert_to_ui_compatible_response(result)
        return ui_response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting complete UI summary for {request_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get complete summary: {str(e)}")


@app.post("/assistant/session")
async def create_assistant_session():
    session_id = await session_manager.create_session()
    return {"session_id": session_id}

@app.get("/s3/list")
def list_s3_files(prefix: str = "uploads/"):
    """List files in S3 bucket under a given prefix (default: uploads/)"""
    files = s3_storage.list_files(prefix)
    return {"files": files}

@app.get("/s3/download")
def download_s3_file(key: str):
    """Download a file from S3 by key"""
    file_bytes = s3_storage.download_file(key)
    if not file_bytes:
        raise HTTPException(status_code=404, detail="File not found in S3")
    return StreamingResponse(iter([file_bytes]), media_type="application/octet-stream", headers={"Content-Disposition": f"attachment; filename={key.split('/')[-1]}"})

# Error handlers
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler for unhandled errors"""
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "detail": str(exc) if os.getenv("DEBUG") else "An unexpected error occurred"
        }
    )

# --- Assistant/Chatbot Imports ---
from src.assistant.session_manager import SessionManager
from src.assistant.chatbot import LegalChatbot
import weaviate

# --- Assistant Response Models ---
class ChatResponse(BaseModel):
    """Response model for chat endpoint"""
    answer: str

# --- Assistant/Chatbot Initialization ---
from src.config import config

# Global flag to prevent duplicate initialization
_app_initialized = False

assistant_chatbot = None
assistant_weaviate_client = None

def get_chatbot():
    global assistant_chatbot
    if assistant_chatbot is None:
        raise RuntimeError("Chatbot not initialized")
    return assistant_chatbot

@app.on_event("startup")
async def on_startup():
    global assistant_chatbot, assistant_weaviate_client, _app_initialized
    
    # Prevent duplicate initialization
    if _app_initialized:
        logger.info("App already initialized, skipping...")
        return
        
    try:
        logger.info("Initializing app...")
        await session_manager.connect()
        import weaviate
        from src.config import config
        assistant_weaviate_client = weaviate.connect_to_local(
            host=config.WEAVIATE_HOST,
            port=config.WEAVIATE_PORT,
            skip_init_checks=True
        )
        assistant_chatbot = LegalChatbot(
            redis_client=session_manager,
            weaviate_client=assistant_weaviate_client,
            openai_api_key=config.OPENAI_API_KEY,
            top_n=3
        )
        # Start background cleanup task
        asyncio.create_task(cleanup_old_workflows())
        _app_initialized = True
        logger.info("App initialization completed")
        
    except Exception as e:
        logger.error(f"Error during app startup: {e}")
        raise

@app.on_event("shutdown")
async def on_shutdown():
    global _app_initialized
    await session_manager.close()
    _app_initialized = False  # Reset flag for clean restart
    logger.info("App shutdown completed")

# --- Assistant Endpoints ---

@app.post("/assistant/chat", response_model=ChatResponse)
async def assistant_chat(
    session_id: str = Body(...),
    user_query: str = Body(...)
):
    session_id = validate_session_id(session_id)
    print(f"[DEBUG] /assistant/chat called with session_id={session_id}")
    if not assistant_chatbot:
        raise HTTPException(status_code=500, detail="Chatbot not initialized")
    answer = await assistant_chatbot.chat(session_id, user_query)
    print(f"[DEBUG] /assistant/chat answer: {answer}")
    return ChatResponse(answer=answer)

root_app = FastAPI()

# Add a root endpoint that explains the API structure
@root_app.get("/")
async def root_info():
    return {
        "message": "Legal Document Summarization API",
        "version": "1.0.0",
        "endpoints": {
            "summarization": "/api/summarize-ui",
            "get_summary": "/api/summary/{request_id}",
            "assistant_session": "/api/assistant/session",
            "assistant_chat": "/api/assistant/chat",
            "health": "/api/health",
            "documentation": "/api/docs"
        },
        "note": "All API endpoints are available under the /api prefix"
    }

# Add startup and shutdown handlers to root_app
@root_app.on_event("startup")
async def root_app_startup():
    # Initialize session manager and chatbot for root_app
    global assistant_chatbot, assistant_weaviate_client, _app_initialized
    
    # Prevent duplicate initialization
    if _app_initialized:
        logger.info("App already initialized via app startup, skipping root_app initialization...")
        
        # Validate that everything is properly initialized
        if not session_manager.redis:
            logger.warning("Session manager Redis not connected despite initialization flag. Reconnecting...")
            await session_manager.connect()
            
        if not assistant_chatbot:
            logger.warning("Chatbot not initialized despite initialization flag. This shouldn't happen.")
            
        return
        
    try:
        logger.info("Starting root_app initialization...")
        
        # Ensure Redis connection
        if not session_manager.redis:
            logger.info("Connecting to Redis...")
            await session_manager.connect()
            logger.info(f"Redis connection established: {session_manager.redis}")
        else:
            logger.info("Redis already connected")
        
        # Test Redis connection
        try:
            await session_manager.redis.ping()
            logger.info("Redis ping successful")
        except Exception as e:
            logger.error(f"Redis ping failed: {e}")
            
        # Initialize Weaviate client
        import weaviate
        from src.config import config
        logger.info("Connecting to Weaviate...")
        assistant_weaviate_client = weaviate.connect_to_local(
            host=config.WEAVIATE_HOST,
            port=config.WEAVIATE_PORT,
            skip_init_checks=True
        )
        logger.info("Weaviate connection established")
        
        # Initialize chatbot
        logger.info("Initializing chatbot...")
        
        assistant_chatbot = LegalChatbot(
            redis_client=session_manager,
            weaviate_client=assistant_weaviate_client,
            openai_api_key=config.OPENAI_API_KEY,
            top_n=3
        )
        
        # Start background cleanup task
        asyncio.create_task(cleanup_old_workflows())
        
        _app_initialized = True
        logger.info("Root_app initialization completed successfully")
        
    except Exception as e:
        logger.error(f"Error during root_app startup: {e}")
        raise

@root_app.on_event("shutdown")
async def root_app_shutdown():
    global _app_initialized
    try:
        await session_manager.close()
        _app_initialized = False  # Reset flag for clean restart
        logger.info("Root_app shutdown completed")
    except Exception as e:
        logger.error(f"Error during root_app shutdown: {e}")

# Mount the main app under /api
root_app.mount("/api", app)

# Add CORS middleware to root_app as well
root_app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if __name__ == "__main__":
    # Run the server
    logger.info("✅ Starting Summarization API server on port 8005")
    uvicorn.run(
        "summarization_api:root_app",
        host="0.0.0.0",
        port=8005,
        reload=True,
        log_level="info"
    )
