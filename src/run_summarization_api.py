#!/usr/bin/env python3
"""
Startup script for Legal Document Summarization API

This script sets up the environment and starts the FastAPI server.
"""

import os
import sys
from pathlib import Path
import logging

from dotenv import load_dotenv

# Setup OpenTelemetry
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.sdk.resources import SERVICE_NAME, Resource

# Load environment variables
load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env")

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def setup_opentelemetry():
    """Configure OpenTelemetry for tracing"""
    resource = Resource(attributes={
        SERVICE_NAME: "summarization-api"
    })
    
    trace.set_tracer_provider(TracerProvider(resource=resource))
    
    # Configure exporter to send traces to OpenTelemetry Collector
    otlp_exporter = OTLPSpanExporter(
        endpoint=os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4317")
    )
    
    span_processor = BatchSpanProcessor(otlp_exporter)
    trace.get_tracer_provider().add_span_processor(span_processor)
    
    logger.info("✅ OpenTelemetry tracing configured")

def check_environment():
    """Check if all required environment variables are set"""
    required_vars = [
        "OPENAI_API_KEY",
        "PINECONE_API_KEY",
        "AZURE_STORAGE_CONNECTION_STRING"
    ]
    
    missing_vars = []
    for var in required_vars:
        if not os.getenv(var):
            missing_vars.append(var)
    
    if missing_vars:
        logger.error(f"Missing required environment variables: {missing_vars}")
        logger.error("Please set these in your .env file or environment")
        return False
    
    return True

def check_static_directory():
    """Ensure static directory exists for web interface"""
    static_dir = Path("static")
    if not static_dir.exists():
        logger.warning("Static directory not found. Creating...")
        static_dir.mkdir(exist_ok=True)
    
    index_file = static_dir / "index.html"
    if not index_file.exists():
        logger.error("static/index.html not found. Web interface will not work.")
        return False
    
    return True

def main():
    """Main startup function"""
    logger.info("🚀 Starting Legal Document Summarization API")
    
    # Setup OpenTelemetry
    setup_opentelemetry()
    
    # Check environment
    if not check_environment():
        sys.exit(1)
    
    # Check static files
    if not check_static_directory():
        logger.warning("Web interface may not work properly")
    
    # Import and run the API
    try:
        import uvicorn
        from summarization_api import app
        from prometheus_fastapi_instrumentator import Instrumentator
        
        # Setup Prometheus metrics for FastAPI
        Instrumentator().instrument(app).expose(app)
        
        # Instrument FastAPI with OpenTelemetry
        FastAPIInstrumentor.instrument_app(app)
        
        logger.info("✅ All dependencies loaded successfully")
        logger.info("📊 API Documentation available at: http://localhost:8001/docs")
        logger.info("🎨 Web Interface available at: http://localhost:8001/demo")
        logger.info("📈 Prometheus metrics available at: http://localhost:8001/metrics")
        logger.info("⚖️ Starting server...")
        
        # Run the server
        uvicorn.run(
            app,
            host="0.0.0.0",
            port=8001,
            reload=False,  # Set to True for development
            log_level="info"
        )
        
    except ImportError as e:
        logger.error(f"Import error: {e}")
        logger.error("Please install required dependencies:")
        logger.error("pip install -r requirements_summarization.txt")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Failed to start server: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
