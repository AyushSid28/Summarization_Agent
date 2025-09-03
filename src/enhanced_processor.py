#!/usr/bin/env python3
"""
Enhanced Legal Document Processor with Multi-Index Pinecone Strategy
"""

import os
import sys
import json
import fitz  # PyMuPDF
import hashlib
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime
from enum import Enum
from dataclasses import dataclass
import asyncio

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / "src"))

from dotenv import load_dotenv
load_dotenv()

try:
    from openai import OpenAI
    from src.agents.optimized_weaviate_agent import OptimizedWeaviateAgent
    from src.indexing_strategy import IndexType
    import spacy
    import re
except ImportError as e:
    print(f"Missing required packages: {e}")
    print("Install with: pip install openai spacy")
    sys.exit(1)

class DocumentType(Enum):
    """Legal document types with enhanced classification"""
    TERM_SHEET = "term_sheet"
    FORM_10K = "form_10k"
    FORM_10Q = "form_10q"
    FORM_8K = "form_8k"
    CONTRACT = "contract"
    CREDIT_AGREEMENT = "credit_agreement"
    LEASE_AGREEMENT = "lease_agreement"
    PURCHASE_AGREEMENT = "purchase_agreement"
    MERGER_AGREEMENT = "merger_agreement"
    PARTNERSHIP_AGREEMENT = "partnership_agreement"
    SERVICE_AGREEMENT = "service_agreement"
    COURT_FILING = "court_filing"
    LEGAL_BRIEF = "legal_brief"
    PATENT_APPLICATION = "patent_application"
    GENERAL = "general"

@dataclass
class DocumentAnnotation:
    """Document annotation with classification and entities"""
    document_type: DocumentType
    confidence: float
    key_sections: List[str]
    legal_entities: List[str]
    financial_terms: List[str]
    dates: List[str]
    metadata: Dict[str, Any]

@dataclass
class ProcessedChunk:
    """Processed document chunk with rich metadata"""
    chunk_id: str
    text: str
    document_type: DocumentType
    section_type: str
    page_number: int
    legal_entities: List[str]
    financial_terms: List[str]
    citations: List[str]
    cross_references: List[str]
    embedding: Optional[List[float]] = None
    metadata: Optional[Dict[str, Any]] = None

class EnhancedLegalDocumentProcessor:
    """Enhanced processor with multi-index Pinecone strategy"""
    
    def __init__(self):
        """Initialize the enhanced processor"""
        print("🚀 Initializing Enhanced Legal Document Processor...")
        
        # Initialize OpenAI client
        self.openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        
        # Initialize multi-index Weaviate agent
        self.weaviate_agent = OptimizedWeaviateAgent()
        
        # Initialize spaCy for NLP
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            print("⚠️ spaCy model not found. Install with: python -m spacy download en_core_web_sm")
            self.nlp = None
        
        # Document type patterns for classification
        self.doc_type_patterns = {
            DocumentType.TERM_SHEET: re.compile(
                r'\b(?:term\s+sheet|final\s+term\s+sheet|investment\s+terms|series\s+[a-z]|valuation|liquidation\s+preference|'
                r'senior\s+notes|convertible\s+notes|bond\s+terms|note\s+terms|offering\s+terms|securities\s+terms)\b',
                re.IGNORECASE
            ),
            DocumentType.FORM_10K: re.compile(
                r'\b(?:form\s+10-k|annual\s+report|business\s+overview|risk\s+factors|financial\s+statements)\b',
                re.IGNORECASE
            ),
            DocumentType.FORM_10Q: re.compile(
                r'\b(?:form\s+10-q|quarterly\s+report|interim\s+financial|quarterly\s+results)\b',
                re.IGNORECASE
            ),
            DocumentType.CONTRACT: re.compile(
                r'\b(?:agreement|contract|whereas|party|parties|consideration|performance|breach)\b',
                re.IGNORECASE
            ),
            DocumentType.CREDIT_AGREEMENT: re.compile(
                r'\b(?:credit\s+agreement|loan\s+agreement|credit\s+facility|revolving\s+credit|borrower|lender|interest\s+rate.*facility|covenant)\b',
                re.IGNORECASE
            )
        }
        
        # Financial terms patterns
        self.financial_patterns = re.compile(
            r'\b(?:\$[\d,]+(?:\.\d{2})?(?:\s*(?:million|billion|thousand))?|'
            r'interest\s+rate|dividend|equity|debt|revenue|profit|loss|ebitda|'
            r'valuation|liquidation|preferred\s+stock|common\s+stock)\b',
            re.IGNORECASE
        )
        
        print("✅ Enhanced Legal Document Processor initialized!")
    
    def extract_text_from_pdf(self, file_path: str) -> List[Dict[str, Any]]:
        """Extract text from PDF with page-level metadata"""
        try:
            doc = fitz.open(file_path)
            pages = []
            
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                text = page.get_text()
                
                # Extract metadata
                page_data = {
                    'page_number': page_num + 1,
                    'text': text,
                    'char_count': len(text),
                    'word_count': len(text.split()),
                    'method': 'PyMuPDF'
                }
                pages.append(page_data)
            
            doc.close()
            return pages
            
        except Exception as e:
            print(f"❌ Error extracting text from {file_path}: {e}")
            return []
    
    def annotate_document(self, text: str, filename: str) -> DocumentAnnotation:
        """Classify document and extract entities"""
        
        # Document classification
        doc_type, confidence = self._classify_document(text)
        
        # Extract key sections
        key_sections = self._extract_key_sections(text, doc_type)
        
        # Extract entities
        legal_entities = self._extract_legal_entities(text)
        financial_terms = self._extract_financial_terms(text)
        dates = self._extract_dates(text)
        
        metadata = {
            "filename": filename,
            "text_length": len(text),
            "word_count": len(text.split()),
            "entity_counts": {
                "legal_entities": len(legal_entities),
                "financial_terms": len(financial_terms),
                "dates": len(dates)
            },
            "processed_at": datetime.now().isoformat()
        }
        
        return DocumentAnnotation(
            document_type=doc_type,
            confidence=confidence,
            key_sections=key_sections,
            legal_entities=legal_entities,
            financial_terms=financial_terms,
            dates=dates,
            metadata=metadata
        )
    
    def _classify_document(self, text: str) -> Tuple[DocumentType, float]:
        """Classify document type using pattern matching"""
        scores = {}
        
        for doc_type, pattern in self.doc_type_patterns.items():
            matches = len(pattern.findall(text))
            # Normalize by document length
            score = matches / max(len(text.split()), 1) * 1000
            scores[doc_type] = score
        
        if not scores or max(scores.values()) == 0:
            return DocumentType.GENERAL, 0.5
        
        best_type = max(scores, key=scores.get)
        max_score = scores[best_type]
        
        # Convert to confidence score
        confidence = min(max_score * 0.1 + 0.5, 1.0)
        
        return best_type, confidence
    
    def _extract_key_sections(self, text: str, doc_type: DocumentType) -> List[str]:
        """Extract key sections based on document type"""
        sections = []
        
        # Common section patterns
        section_patterns = [
            r'(?:section|article|part)\s+\d+[.\):]?\s*([^\n]+)',
            r'^([A-Z][A-Z\s]+)$',  # All caps lines
            r'^\d+\.\s*([^\n]+)',    # Numbered sections
        ]
        
        for pattern in section_patterns:
            matches = re.findall(pattern, text, re.MULTILINE | re.IGNORECASE)
            sections.extend([match.strip() for match in matches if len(match.strip()) > 3])
        
        return list(set(sections))[:10]  # Limit to top 10 unique sections
    
    def _extract_legal_entities(self, text: str) -> List[str]:
        """Extract legal entities using spaCy if available"""
        entities = []
        
        if self.nlp:
            doc = self.nlp(text)
            for ent in doc.ents:
                if ent.label_ in ["ORG", "PERSON", "GPE"]:
                    entities.append(ent.text.strip())
        else:
            # Fallback pattern-based extraction
            entity_patterns = [
                r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+(?:Inc|LLC|Corp|Ltd|LP|Company)\b',
                r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3}\b'
            ]
            
            for pattern in entity_patterns:
                matches = re.findall(pattern, text)
                entities.extend(matches)
        
        return list(set(entities))[:20]  # Limit to top 20 unique entities
    
    def _extract_financial_terms(self, text: str) -> List[str]:
        """Extract financial terms and amounts"""
        terms = self.financial_patterns.findall(text)
        return list(set(terms))[:15]  # Limit to top 15 unique terms
    
    def _extract_dates(self, text: str) -> List[str]:
        """Extract dates from text"""
        date_patterns = [
            r'\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}\b',
            r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b',
            r'\b\d{4}-\d{2}-\d{2}\b'
        ]
        
        dates = []
        for pattern in date_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            dates.extend(matches)
        
        return list(set(dates))[:10]  # Limit to top 10 unique dates
    
    def intelligent_chunking(self, pages: List[Dict[str, Any]], annotation: DocumentAnnotation) -> List[ProcessedChunk]:
        """Create intelligent chunks based on document type and content"""
        chunks = []
        chunk_size = 1000
        chunk_overlap = 200
        
        full_text = "\n".join([page['text'] for page in pages])
        
        # Simple chunking with overlap
        start = 0
        chunk_id = 0
        
        while start < len(full_text):
            end = start + chunk_size
            chunk_text = full_text[start:end]
            
            # Find natural break point
            if end < len(full_text):
                last_period = chunk_text.rfind('.')
                last_newline = chunk_text.rfind('\n')
                break_point = max(last_period, last_newline)
                
                if break_point > start + chunk_size * 0.5:  # At least half the chunk
                    chunk_text = chunk_text[:break_point + 1]
                    end = start + break_point + 1
            
            # Determine page number for this chunk
            page_num = self._get_page_number_for_position(start, pages)
            
            # Extract chunk-specific entities
            chunk_entities = self._extract_legal_entities(chunk_text)
            chunk_financial_terms = self._extract_financial_terms(chunk_text)
            chunk_citations = self._extract_citations(chunk_text)
            
            # Determine section type
            section_type = self._determine_section_type(chunk_text, annotation.document_type)
            
            chunk = ProcessedChunk(
                chunk_id=f"{annotation.metadata['filename']}_{chunk_id:04d}",
                text=chunk_text.strip(),
                document_type=annotation.document_type,
                section_type=section_type,
                page_number=page_num,
                legal_entities=chunk_entities,
                financial_terms=chunk_financial_terms,
                citations=chunk_citations,
                cross_references=[]  # Could be enhanced
            )
            
            chunks.append(chunk)
            chunk_id += 1
            start = end - chunk_overlap
        
        return chunks
    
    def _get_page_number_for_position(self, position: int, pages: List[Dict[str, Any]]) -> int:
        """Determine page number for text position"""
        current_pos = 0
        for page in pages:
            page_length = len(page['text'])
            if position <= current_pos + page_length:
                return page['page_number']
            current_pos += page_length
        return pages[-1]['page_number'] if pages else 1
    
    def _determine_section_type(self, text: str, doc_type: DocumentType) -> str:
        """Determine the section type based on content"""
        section_patterns = {
            "financial_statements": r'\b(?:balance\s+sheet|income\s+statement|cash\s+flow|financial\s+position)\b',
            "risk_factors": r'\b(?:risk\s+factors?|risks?|uncertainties)\b',
            "business_overview": r'\b(?:business\s+overview|company\s+overview|operations)\b',
            "legal_proceedings": r'\b(?:legal\s+proceedings?|litigation|lawsuits?)\b',
            "investment_terms": r'\b(?:investment\s+terms?|liquidation\s+preference|anti.?dilution)\b',
            "governance": r'\b(?:board|directors?|governance|voting\s+rights?)\b'
        }
        
        for section_type, pattern in section_patterns.items():
            if re.search(pattern, text, re.IGNORECASE):
                return section_type
        
        return "general"
    
    def _extract_citations(self, text: str) -> List[str]:
        """Extract legal citations"""
        citation_patterns = [
            r'\b\d+\s+[A-Z][a-z]+\.?\s+\d+\b',  # Case citations
            r'\b\d+\s+U\.?S\.?C?\.?\s+§?\s*\d+\b',  # USC references
            r'\bSEC\s+Rule\s+\d+[a-z]?-\d+\b'   # SEC rules
        ]
        
        citations = []
        for pattern in citation_patterns:
            matches = re.findall(pattern, text)
            citations.extend(matches)
        
        return list(set(citations))[:10]  # Limit to top 10 unique citations
    
    def create_embeddings(self, chunks: List[ProcessedChunk]) -> List[Dict[str, Any]]:
        """Create embeddings for chunks with rich metadata"""
        embeddings = []
        
        for chunk in chunks:
            try:
                # Generate embedding
                response = self.openai_client.embeddings.create(
                    model="text-embedding-3-small",
                    input=chunk.text,
                    dimensions=384  # Match Pinecone index dimensions
                )
                
                embedding_vector = response.data[0].embedding
                
                # Create embedding metadata
                metadata = {
                    "chunk_id": chunk.chunk_id,
                    "parent_doc": chunk.chunk_id.split('_')[0],
                    "document_type": chunk.document_type.value,
                    "section_type": chunk.section_type,
                    "page_number": chunk.page_number,
                    "legal_entities": chunk.legal_entities,
                    "financial_terms": chunk.financial_terms,
                    "citations": chunk.citations,
                    "cross_references": chunk.cross_references,
                    "text_length": len(chunk.text),
                    "confidence_score": 0.95,  # Default high confidence
                    "created_at": datetime.now().isoformat(),
                    "checksum": hashlib.md5(chunk.text.encode()).hexdigest()
                }
                
                embedding_data = {
                    "embedding": embedding_vector,
                    "metadata": metadata,
                    "chunk_data": {
                        "text": chunk.text,
                        "metadata": metadata
                    }
                }
                
                embeddings.append(embedding_data)
                
            except Exception as e:
                print(f"❌ Error creating embedding for chunk {chunk.chunk_id}: {e}")
                continue
        
        return embeddings
    
    def store_in_weaviate(self, embeddings: List[Dict[str, Any]]) -> bool:
        """Store embeddings in Weaviate with enhanced metadata"""
        try:
            print(f"📤 Storing {len(embeddings)} embeddings in Weaviate...")
            
            # Convert embeddings to chunks format for Weaviate agent
            chunks = []
            for emb in embeddings:
                chunk = {
                    'text': emb['chunk_data']['text'],
                    'metadata': emb['metadata']
                }
                chunks.append(chunk)
            
            # Use Weaviate agent for storage
            result = self.weaviate_agent.multi_index_upsert(chunks, embeddings)
            
            print("✅ All embeddings stored successfully!")
            return True
            
        except Exception as e:
            print(f"❌ Error storing embeddings: {e}")
            return False
    
    async def process_pdf_file(self, file_path: str) -> bool:
        """Process a PDF file through the complete enhanced pipeline"""
        try:
            print(f"🚀 Starting enhanced processing for {file_path}")
            
            # Step 1: Extract text from PDF
            print("📄 Extracting text from PDF...")
            pages = self.extract_text_from_pdf(file_path)
            if not pages:
                print("❌ No text extracted from PDF")
                return False
            
            # Combine all pages for document-level analysis
            full_text = "\n".join([page['text'] for page in pages])
            filename = Path(file_path).name
            
            # Step 2: Document annotation and classification
            print("🏷️ Annotating and classifying document...")
            annotation = self.annotate_document(full_text, filename)
            print(f"✅ Classified as {annotation.document_type.value} (confidence: {annotation.confidence:.2f})")
            
            # Step 3: Intelligent chunking
            print("✂️ Performing intelligent chunking...")
            chunks = self.intelligent_chunking(pages, annotation)
            print(f"✅ Created {len(chunks)} intelligent chunks")
            
            # Step 4: Create embeddings
            print("🧠 Creating embeddings with enhanced metadata...")
            embeddings = self.create_embeddings(chunks)
            print(f"✅ Generated {len(embeddings)} embeddings")
            
            # Step 5: Store in Weaviate
            print("💾 Storing in Weaviate with multi-index strategy...")
            success = self.store_in_weaviate(embeddings)
            
            if success:
                print(f"🎉 Successfully processed {filename} through enhanced pipeline!")
                print(f"📊 Summary:")
                print(f"   • Document Type: {annotation.document_type.value}")
                print(f"   • Classification Confidence: {annotation.confidence:.2f}")
                print(f"   • Pages Processed: {len(pages)}")
                print(f"   • Chunks Created: {len(chunks)}")
                print(f"   • Legal Entities: {len(annotation.legal_entities)}")
                print(f"   • Financial Terms: {len(annotation.financial_terms)}")
                print(f"   • Dates Found: {len(annotation.dates)}")
                return True
            else:
                print("❌ Failed to store embeddings in Pinecone")
                return False
                
        except Exception as e:
            print(f"❌ Error in enhanced PDF processing: {e}")
            return False
    
    def search_similar(self, query: str, top_k: int = 5, document_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """Search for similar documents using the multi-index strategy"""
        try:
            # Generate query embedding
            response = self.openai_client.embeddings.create(
                model="text-embedding-3-small",
                input=query,
                dimensions=384  # Match Pinecone index dimensions
            )
            
            query_vector = response.data[0].embedding
            
            # Build query context
            query_context = {
                "max_results": top_k,
                "include_metadata": True
            }
            
            if document_type:
                query_context["filters"] = {"document_type": document_type}
            
            # Use enhanced Weaviate agent for intelligent search
            results = self.weaviate_agent.intelligent_search(query_vector, query_context)
            
            return results
            
        except Exception as e:
            print(f"❌ Error searching: {e}")
            return [] 