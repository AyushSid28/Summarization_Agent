#!/usr/bin/env python3
"""
Verify Pinecone Multi-Index Setup for Legal Document Processing
"""

import os
import sys
from pathlib import Path
from typing import Dict, Any, List

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / "src"))

from dotenv import load_dotenv
load_dotenv()

try:
    from pinecone import Pinecone
    from src.indexing_strategy import LegalDocumentIndexingStrategy, IndexType
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
except ImportError as e:
    print(f"Missing required packages: {e}")
    print("Install with: pip install pinecone rich")
    sys.exit(1)

console = Console()

def verify_pinecone_indices() -> Dict[str, Any]:
    """Verify that all required Pinecone indices exist"""
    
    console.print(Panel.fit("🔍 Verifying Pinecone Multi-Index Setup", style="bold blue"))
    
    # Initialize Pinecone
    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        console.print("❌ PINECONE_API_KEY not found in environment")
        return {"status": "error", "message": "Missing API key"}
    
    try:
        pc = Pinecone(api_key=api_key)
        strategy = LegalDocumentIndexingStrategy()
        
        # Get existing indices
        existing_indices = [idx.name for idx in pc.list_indexes()]
        console.print(f"📋 Found {len(existing_indices)} existing indices in Pinecone")
        
        # Check required indices
        results = {
            "status": "success",
            "indices_status": {},
            "missing_indices": [],
            "existing_indices": existing_indices
        }
        
        # Create verification table
        table = Table(show_header=True, header_style="bold magenta")
        table.add_column("Index Type", style="dim")
        table.add_column("Index Name", style="cyan")
        table.add_column("Status", justify="center")
        table.add_column("Dimension", justify="center")
        table.add_column("Metric", justify="center")
        
        for index_type, config in strategy.index_configs.items():
            if config.name in existing_indices:
                status = "✅ EXISTS"
                results["indices_status"][index_type.value] = "exists"
            else:
                status = "❌ MISSING"
                results["indices_status"][index_type.value] = "missing"
                results["missing_indices"].append(config.name)
            
            table.add_row(
                index_type.value.replace("_", " ").title(),
                config.name,
                status,
                str(config.dimension),
                config.metric
            )
        
        console.print(table)
        
        # Summary
        missing_count = len(results["missing_indices"])
        total_count = len(strategy.index_configs)
        
        if missing_count == 0:
            console.print("\n🎉 All required indices are available!")
            console.print("✅ Your system is ready for multi-index document processing.")
        else:
            console.print(f"\n⚠️  {missing_count} out of {total_count} indices are missing:")
            for missing in results["missing_indices"]:
                console.print(f"   • {missing}")
            console.print("\n🔧 Run setup_pinecone_indices.py to create missing indices")
            results["status"] = "incomplete"
        
        return results
        
    except Exception as e:
        console.print(f"❌ Error connecting to Pinecone: {e}")
        return {"status": "error", "message": str(e)}

def get_index_stats() -> Dict[str, Any]:
    """Get statistics for all indices"""
    
    console.print(Panel.fit("📊 Index Statistics", style="bold green"))
    
    try:
        pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
        strategy = LegalDocumentIndexingStrategy()
        
        stats_table = Table(show_header=True, header_style="bold magenta")
        stats_table.add_column("Index Name", style="cyan")
        stats_table.add_column("Total Vectors", justify="center")
        stats_table.add_column("Dimension", justify="center")
        stats_table.add_column("Namespaces", justify="center")
        
        total_vectors = 0
        
        for index_type, config in strategy.index_configs.items():
            try:
                index = pc.Index(config.name)
                stats = index.describe_index_stats()
                
                vector_count = stats.total_vector_count
                total_vectors += vector_count
                
                namespace_count = len(stats.namespaces) if stats.namespaces else 0
                
                stats_table.add_row(
                    config.name,
                    str(vector_count),
                    str(stats.dimension),
                    str(namespace_count)
                )
                
            except Exception as e:
                stats_table.add_row(
                    config.name,
                    "ERROR",
                    "N/A",
                    "N/A"
                )
        
        console.print(stats_table)
        console.print(f"\n📈 Total vectors across all indices: {total_vectors:,}")
        
        return {"total_vectors": total_vectors}
        
    except Exception as e:
        console.print(f"❌ Error getting index statistics: {e}")
        return {"error": str(e)}

def main():
    """Main verification function"""
    
    # Step 1: Verify indices exist
    verification_result = verify_pinecone_indices()
    
    if verification_result["status"] == "error":
        console.print(f"\n❌ Setup verification failed: {verification_result['message']}")
        return
    
    # Step 2: Get statistics if indices exist
    if verification_result["status"] == "success":
        get_index_stats()
        
        console.print(Panel.fit(
            "🚀 Multi-Index Strategy Ready!\n\n"
            "Your Azure processor will now store vectors in:\n"
            "• Semantic Index (primary search)\n"
            "• Legal Entities Index (entity-focused)\n"
            "• Citations Index (legal precedents)\n"
            "• Sections Index (document structure)\n"
            "• Temporal Index (time-based queries)",
            style="bold green"
        ))
    else:
        console.print(Panel.fit(
            "⚠️  Setup Incomplete\n\n"
            "Some indices are missing. Run:\n"
            "python setup_pinecone_indices.py\n\n"
            "to create all required indices.",
            style="bold yellow"
        ))

if __name__ == "__main__":
    main() 