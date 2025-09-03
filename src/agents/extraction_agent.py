from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field
from .base_agent import BaseAgent, AgentState
import fitz  # PyMuPDF
import docx
import json
from langchain_core.agents import AgentAction, AgentFinish
from langchain.agents import AgentExecutor
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
import hashlib
from difflib import SequenceMatcher
import pytesseract
from pdf2image import convert_from_bytes
import cv2
import numpy as np
from ..config import config
import logging

class ExtractedContent(BaseModel):
    """Model for extracted document content"""
    text: str
    structure: Dict[str, Any]
    language: str
    confidence_scores: Dict[str, float]
    page_checksums: List[str]
    layout_info: Dict[str, Any]
    extraction_method: str = Field(default="pymupdf")  # Add separate field for extraction method

class ExtractionState(AgentState):
    """State specific to extraction agent"""
    extracted_contents: List[ExtractedContent] = Field(default_factory=list)
    extraction_metrics: Dict[str, Any] = Field(default_factory=dict)

class ExtractionAgent(BaseAgent):
    def __init__(self):
        super().__init__("extraction_agent")
        
        # Initialize logging
        self.logger = logging.getLogger(self.name)
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)
        
        # Initialize LLM and agent
        self.llm = ChatOpenAI(temperature=0)
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", "You are an AI agent responsible for extracting content from legal documents. "
                      "Your task is to ensure 100% accuracy in content extraction while preserving "
                      "document structure, formatting, and relationships."),
            ("user", "{input}")
        ])
        
        self.agent_executor = AgentExecutor(
            agent=self.prompt,
            tools=[],  # Custom tools can be added here
            verbose=True
        )
        
        # Initialize OCR (make it optional)
        try:
            pytesseract.pytesseract.tesseract_cmd = config.TESSERACT_PATH
            self.ocr_available = True
        except:
            self.logger.warning("Tesseract OCR not available - will use PyMuPDF only")
            self.ocr_available = False
    
    def calculate_page_checksum(self, page_content: str) -> str:
        """Calculate checksum for a page's content"""
        return hashlib.sha256(page_content.encode()).hexdigest()
    
    def extract_with_pymupdf(self, content: bytes) -> Dict[str, Any]:
        """Extract content using PyMuPDF"""
        doc = fitz.open(stream=content, filetype="pdf")
        text_content = []
        structure = {"pages": []}
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            
            # Extract text with formatting
            text = page.get_text("dict")
            text_content.append(text)
            
            # Extract layout information
            blocks = page.get_text("blocks")
            tables = page.find_tables()
            images = page.get_images()
            
            # Store page structure
            structure["pages"].append({
                "page_number": page_num + 1,
                "blocks": blocks,
                "tables": [table.bbox for table in tables],
                "images": images
            })
        
        return {
            "text": text_content,
            "structure": structure
        }
    
    def extract_with_tesseract(self, content: bytes) -> Dict[str, Any]:
        """Extract content using Tesseract OCR"""
        # Convert PDF to images
        images = convert_from_bytes(content)
        text_content = []
        structure = {"pages": []}
        
        for i, image in enumerate(images):
            # Convert to OpenCV format
            img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            
            # Image preprocessing
            gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
            denoised = cv2.fastNlMeansDenoising(gray)
            
            # OCR with detailed output
            ocr_data = pytesseract.image_to_data(denoised, output_type=pytesseract.Output.DICT)
            
            # Extract text and confidence scores
            page_text = []
            confidences = []
            blocks = []
            
            for j in range(len(ocr_data["text"])):
                if int(ocr_data["conf"][j]) > -1:  # Filter out low confidence
                    text = ocr_data["text"][j]
                    conf = float(ocr_data["conf"][j])
                    
                    if text.strip():
                        page_text.append(text)
                        confidences.append(conf)
                        
                        # Store block information
                        blocks.append({
                            "text": text,
                            "confidence": conf,
                            "bbox": (
                                ocr_data["left"][j],
                                ocr_data["top"][j],
                                ocr_data["left"][j] + ocr_data["width"][j],
                                ocr_data["top"][j] + ocr_data["height"][j]
                            )
                        })
            
            text_content.append(" ".join(page_text))
            structure["pages"].append({
                "page_number": i + 1,
                "blocks": blocks,
                "average_confidence": sum(confidences) / len(confidences) if confidences else 0
            })
        
        return {
            "text": text_content,
            "structure": structure
        }
    
    def compare_extractions(self, extraction1: Dict[str, Any], extraction2: Dict[str, Any]) -> float:
        """Compare two extractions and return similarity score"""
        text1 = " ".join(extraction1["text"])
        text2 = " ".join(extraction2["text"])
        
        return SequenceMatcher(None, text1, text2).ratio()
    
    def process(self, state: ExtractionState) -> ExtractionState:
        """Process documents through extraction pipeline"""
        try:
            for doc in state.input_data.get("documents", []):
                content = doc["content"]
                metadata = doc["metadata"]
                
                # Try simple PyMuPDF extraction first
                extraction_method_used = "pymupdf"
                try:
                    pymupdf_extraction = self.extract_with_pymupdf(content)
                    final_extraction = pymupdf_extraction
                    confidence = 0.9  # High confidence for clean extraction
                    
                    # Only try OCR if PyMuPDF extraction seems incomplete
                    # Check if we have actual text content from the structured extraction
                    extracted_text_length = 0
                    total_pages = len(pymupdf_extraction["text"])
                    
                    self.logger.debug(f"Checking PyMuPDF extraction quality for {total_pages} pages")
                    
                    for page_idx, page_data in enumerate(pymupdf_extraction["text"]):
                        page_text_length = 0
                        if isinstance(page_data, dict):
                            # Extract text from PyMuPDF's structured format (dict format)
                            for block in page_data.get("blocks", []):
                                if block.get("type") == 0:  # Text block
                                    for line in block.get("lines", []):
                                        for span in line.get("spans", []):
                                            span_text = span.get("text", "")
                                            page_text_length += len(span_text)
                        elif isinstance(page_data, str):
                            page_text_length = len(page_data)
                        
                        extracted_text_length += page_text_length
                        self.logger.debug(f"Page {page_idx + 1}: {page_text_length} characters")
                    
                    self.logger.info(f"PyMuPDF extracted {extracted_text_length} total characters from {total_pages} pages")
                    
                    # Use a more reasonable threshold - require at least 50 characters per page on average
                    min_expected_chars = max(100, total_pages * 50)
                    
                    if extracted_text_length < min_expected_chars:
                        self.logger.warning(f"PyMuPDF extraction insufficient ({extracted_text_length} < {min_expected_chars} chars), attempting OCR fallback")
                        if self.ocr_available:
                            try:
                                tesseract_extraction = self.extract_with_tesseract(content)
                                extraction_method_used = "ocr"
                                # Compare extractions
                                similarity_score = self.compare_extractions(
                                    pymupdf_extraction,
                                    tesseract_extraction
                                )
                                
                                if len(tesseract_extraction["text"]) > len(pymupdf_extraction["text"]):
                                    final_extraction = tesseract_extraction
                                    confidence = 0.7  # Lower confidence for OCR
                                else:
                                    final_extraction = self.merge_extractions(
                                        pymupdf_extraction,
                                        tesseract_extraction
                                    )
                                    extraction_method_used = "hybrid"
                                    confidence = (0.9 + 0.7) / 2
                                    
                            except Exception as ocr_error:
                                self.logger.warning(f"OCR extraction failed: {ocr_error}")
                                # Fall back to PyMuPDF only
                                final_extraction = pymupdf_extraction
                                extraction_method_used = "pymupdf_fallback"
                                confidence = 0.8
                        else:
                            self.logger.info("OCR not available, using PyMuPDF extraction only")
                            final_extraction = pymupdf_extraction
                            extraction_method_used = "pymupdf_only"
                            confidence = 0.8
                    
                except Exception as pdf_error:
                    self.logger.error(f"PDF extraction failed: {pdf_error}")
                    extraction_method_used = "fallback"
                    # Create a minimal extraction from raw bytes if possible
                    try:
                        # Try to extract any readable text
                        text_content = content.decode('utf-8', errors='ignore')
                        final_extraction = {
                            "text": [text_content],
                            "structure": {"pages": [{"page_number": 1, "blocks": []}]}
                        }
                        confidence = 0.3
                    except:
                        # Last resort - empty extraction
                        final_extraction = {
                            "text": [""],
                            "structure": {"pages": []}
                        }
                        confidence = 0.0
                
                # Calculate page checksums safely
                page_checksums = []
                for page in final_extraction["text"]:
                    if isinstance(page, str):
                        page_checksums.append(self.calculate_page_checksum(page))
                    else:
                        page_checksums.append(self.calculate_page_checksum(str(page)))
                
                # Create ExtractedContent
                text_content = final_extraction["text"]
                if isinstance(text_content, list):
                    # Convert structured text to plain text
                    plain_text_pages = []
                    for page_data in text_content:
                        if isinstance(page_data, dict):
                            # Extract text from PyMuPDF's structured format
                            page_text = ""
                            for block in page_data.get("blocks", []):
                                if block.get("type") == 0:  # Text block
                                    block_text = ""
                                    for line in block.get("lines", []):
                                        line_text = ""
                                        for span in line.get("spans", []):
                                            span_text = span.get("text", "")
                                            line_text += span_text
                                        if line_text.strip():  # Only add non-empty lines
                                            block_text += line_text.rstrip() + "\n"
                                    if block_text.strip():  # Only add non-empty blocks
                                        page_text += block_text + "\n"  # Add spacing between blocks
                            plain_text_pages.append(page_text.strip())
                        elif isinstance(page_data, str):
                            plain_text_pages.append(page_data)
                        else:
                            plain_text_pages.append(str(page_data))
                    combined_text = "\n\n".join(filter(None, plain_text_pages))  # Filter out empty pages
                else:
                    combined_text = str(text_content)
                
                # Calculate average page confidence
                page_confidences = []
                for page_data in final_extraction["structure"].get("pages", []):
                    if "average_confidence" in page_data:
                        page_confidences.append(page_data["average_confidence"])
                    else:
                        page_confidences.append(confidence)
                
                avg_page_confidence = sum(page_confidences) / len(page_confidences) if page_confidences else confidence
                
                extracted_content = ExtractedContent(
                    text=combined_text,
                    structure=final_extraction["structure"],
                    language="en",  # Add language detection if needed
                    confidence_scores={
                        "overall": confidence,
                        "average_page": avg_page_confidence,
                        "text_quality": confidence * 0.9,  # Estimate text quality
                        "structure_quality": confidence * 0.8  # Estimate structure quality
                    },
                    page_checksums=page_checksums,
                    layout_info=final_extraction["structure"],
                    extraction_method=extraction_method_used
                )
                
                state.extracted_contents.append(extracted_content)
                
                # Update metrics
                state.extraction_metrics[metadata["filename"]] = {
                    "confidence": confidence,
                    "page_count": len(page_checksums),
                    "extraction_method": extraction_method_used
                }
            
            # Update state output_data
            state.output_data = {
                "extracted_contents": state.extracted_contents,
                "total_documents": len(state.extracted_contents),
                "average_confidence": sum(
                    m["confidence"] for m in state.extraction_metrics.values()
                ) / len(state.extraction_metrics) if state.extraction_metrics else 0,
                "extraction_summary": state.extraction_metrics
            }
            
            # Update state metrics
            state.metrics.update({
                "total_documents": len(state.extracted_contents),
                "average_confidence": state.output_data["average_confidence"]
            })
            
        except Exception as e:
            self.logger.error(f"Extraction processing failed: {e}")
            state.error = str(e)
            
            # Create fallback output
            state.output_data = {
                "extracted_contents": [],
                "total_documents": 0,
                "average_confidence": 0.0,
                "extraction_summary": {},
                "error": str(e)
            }
            raise
            
        return state
    
    def merge_extractions(self, ext1: Dict[str, Any], ext2: Dict[str, Any]) -> Dict[str, Any]:
        """Merge two extractions intelligently"""
        merged_text = []
        merged_structure = {"pages": []}
        
        for i in range(len(ext1["text"])):
            # Compare page texts
            text1 = ext1["text"][i]
            text2 = ext2["text"][i]
            
            # Use the longer text as it likely contains more information
            merged_text.append(text1 if len(text1) > len(text2) else text2)
            
            # Merge page structure
            merged_structure["pages"].append({
                "page_number": i + 1,
                "blocks": ext1["structure"]["pages"][i]["blocks"],  # Use PyMuPDF blocks
                "tables": ext1["structure"]["pages"][i].get("tables", []),
                "images": ext1["structure"]["pages"][i].get("images", []),
                "ocr_blocks": ext2["structure"]["pages"][i]["blocks"]  # Keep OCR blocks
            })
        
        return {
            "text": merged_text,
            "structure": merged_structure
        }
    
    def validate_input(self, state: ExtractionState) -> bool:
        """Validate extraction input"""
        if not isinstance(state, ExtractionState):
            raise ValueError("Invalid state type")
        
        if not state.input_data.get("documents"):
            raise ValueError("No documents provided for extraction")
            
        return True
    
    def validate_output(self, state: ExtractionState) -> bool:
        """Validate extraction output"""
        if not state.extracted_contents:
            raise ValueError("No content extracted")
            
        # Validate extraction quality
        for content in state.extracted_contents:
            if content.confidence_scores["overall"] < config.MIN_EXTRACTION_CONFIDENCE:
                raise ValueError(f"Extraction confidence too low: {content.confidence_scores['overall']}")
        
        return True 