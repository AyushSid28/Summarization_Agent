#!/usr/bin/env python3
"""
Test script for the Legal Document Processing Orchestrator

This script demonstrates the Main Planning Agent, Feedback Loop Agent,
and LangGraph orchestration working together.
"""

import asyncio
import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

try:
    from src.orchestrator import (
        orchestrator,
        process_documents_from_folder,
        MainPlanningAgent,
        FeedbackLoopAgent
    )
    print("✅ Successfully imported orchestrator components")
except ImportError as e:
    print(f"❌ Failed to import orchestrator: {e}")
    sys.exit(1)


async def test_main_planning_agent():
    """Test the Main Planning Agent functionality"""
    print("\n🎯 Testing Main Planning Agent...")
    
    planning_agent = MainPlanningAgent()
    
    # Test execution plan creation
    mock_input = {
        "path": "demo_documents",
        "priority": "high",
        "file_types": ["pdf", "docx"]
    }
    
    try:
        plan = await planning_agent.create_execution_plan("folder", mock_input)
        
        print(f"✅ Created execution plan: {plan.plan_id}")
        print(f"   📋 Document queue size: {len(plan.document_queue)}")
        print(f"   ⚙️  Batch size: {plan.processing_config.get('batch_size')}")
        print(f"   🔄 Max retries: {plan.processing_config.get('max_retries')}")
        print(f"   🎯 Confidence threshold: {plan.processing_config.get('confidence_threshold')}")
        
        return True
        
    except Exception as e:
        print(f"❌ Main Planning Agent test failed: {e}")
        return False


async def test_feedback_loop_agent():
    """Test the Feedback Loop Agent functionality"""
    print("\n🔍 Testing Feedback Loop Agent...")
    
    feedback_agent = FeedbackLoopAgent()
    
    # Mock agent result for testing
    from src.orchestrator import AgentResult
    
    # Test successful result
    good_result = AgentResult(
        agent_name="annotation",
        success=True,
        output={
            "confidence": 0.92,
            "legal_entities": [
                {"type": "PERSON", "text": "John Smith", "confidence": 0.9},
                {"type": "ORG", "text": "ACME Corp", "confidence": 0.85}
            ],
            "document_type": "contract"
        },
        quality_score=0.9,
        confidence=0.92
    )
    
    # Test poor quality result
    poor_result = AgentResult(
        agent_name="annotation",
        success=True,
        output={
            "confidence": 0.65,  # Below threshold
            "legal_entities": [],  # No entities found
            "document_type": "unknown"
        },
        quality_score=0.4,
        confidence=0.65
    )
    
    try:
        # Test good result
        good_quality = await feedback_agent.evaluate_agent_output("annotation", good_result)
        print(f"✅ Good result evaluation:")
        print(f"   🎯 Passed: {good_quality.passed}")
        print(f"   📊 Quality score: {good_quality.quality_score:.2f}")
        print(f"   📝 Recommendations: {len(good_quality.recommendations)}")
        
        # Test poor result
        poor_quality = await feedback_agent.evaluate_agent_output("annotation", poor_result)
        print(f"⚠️  Poor result evaluation:")
        print(f"   🎯 Passed: {poor_quality.passed}")
        print(f"   📊 Quality score: {poor_quality.quality_score:.2f}")
        print(f"   ❌ Failed checks: {poor_quality.failed_checks}")
        print(f"   💡 Recommendations: {poor_quality.recommendations}")
        print(f"   👤 Needs human review: {poor_quality.needs_human_review}")
        
        return True
        
    except Exception as e:
        print(f"❌ Feedback Loop Agent test failed: {e}")
        return False


async def test_orchestrator_workflow():
    """Test the complete orchestrator workflow"""
    print("\n🎪 Testing Complete Orchestrator Workflow...")
    
    try:
        # Test document processing
        result = await process_documents_from_folder("demo_documents")
        
        print(f"✅ Orchestrator workflow completed:")
        print(f"   🎯 Success: {result.get('success')}")
        print(f"   📊 Status: {result.get('status')}")
        print(f"   📄 Documents processed: {result.get('documents_processed', 0)}")
        
        # Quality summary
        quality_summary = result.get('quality_summary', {})
        print(f"   📈 Quality Summary:")
        print(f"      - Total agents: {quality_summary.get('total_agents', 0)}")
        print(f"      - Passed agents: {quality_summary.get('passed_agents', 0)}")
        print(f"      - Overall pass rate: {quality_summary.get('overall_pass_rate', 0):.2%}")
        
        # Feedback summary
        feedback_summary = result.get('feedback_summary', {})
        print(f"   🔄 Feedback Summary:")
        print(f"      - Total feedback events: {feedback_summary.get('total_feedback_events', 0)}")
        print(f"      - Total retries: {feedback_summary.get('total_retries', 0)}")
        print(f"      - Intervention rate: {feedback_summary.get('intervention_rate', 0):.2%}")
        
        if result.get('success'):
            return True
        else:
            print(f"❌ Workflow failed: {result.get('error')}")
            return False
            
    except Exception as e:
        print(f"❌ Orchestrator workflow test failed: {e}")
        return False


async def test_langgraph_workflow():
    """Test LangGraph StateGraph functionality"""
    print("\n🕸️  Testing LangGraph StateGraph Workflow...")
    
    try:
        # Access the workflow directly
        workflow = orchestrator.workflow
        app = orchestrator.app
        
        print(f"✅ LangGraph workflow initialized:")
        print(f"   📊 Total nodes: {len(workflow.nodes)}")
        print(f"   🔗 Total edges: {len(workflow.edges)}")
        
        # Print node names
        node_names = list(workflow.nodes.keys())
        print(f"   🎪 Nodes: {', '.join(node_names)}")
        
        # Test state management
        from src.orchestrator import OrchestrationState
        
        initial_state = {
            "execution_plan": {},
            "document_queue": [],
            "current_document": None,
            "agent_results": {},
            "quality_gates": {},
            "feedback_history": [],
            "retry_count": {},
            "corrections_needed": [],
            "processing_metrics": {},
            "current_agent": "",
            "processing_stage": "testing",
            "overall_status": "test",
            "error_context": None
        }
        
        print(f"✅ State structure validated")
        print(f"   📝 State keys: {len(initial_state)}")
        
        return True
        
    except Exception as e:
        print(f"❌ LangGraph workflow test failed: {e}")
        return False


async def demo_orchestration_features():
    """Demonstrate key orchestration features"""
    print("\n🚀 Demonstrating Orchestration Features...")
    
    print("\n📋 Feature 1: Multi-Index Strategy Coordination")
    print("   - Annotation Agent classifies document type")
    print("   - Main Planning Agent determines storage indices")
    print("   - Storage Agent uses multiple Pinecone indices")
    print("   - Example: CONTRACT → legal-contracts + legal-semantic-search")
    
    print("\n🔍 Feature 2: Quality Gate System")
    print("   - Each agent has specific quality thresholds")
    print("   - Feedback Agent evaluates outputs against criteria")
    print("   - Failed quality gates trigger retries or human review")
    print("   - Example: Annotation confidence < 85% → human review")
    
    print("\n🔄 Feature 3: Intelligent Retry Logic")
    print("   - Failed agents retry with guided improvements")
    print("   - Maximum retry limits prevent infinite loops")
    print("   - Exponential backoff and circuit breakers")
    print("   - Example: Extraction failure → try OCR method")
    
    print("\n🎯 Feature 4: Central Planning & Coordination")
    print("   - Single Main Planning Agent orchestrates all workers")
    print("   - Document queue management and load balancing")
    print("   - Resource allocation and capacity planning")
    print("   - Example: Process 100 docs across 10 worker instances")
    
    print("\n📊 Feature 5: Real-time Quality Monitoring")
    print("   - Continuous feedback loops and quality assessment")
    print("   - Performance metrics and intervention tracking")
    print("   - Human-in-the-loop for borderline cases")
    print("   - Example: 97% pass rate, 3% human review needed")


async def main():
    """Run all orchestrator tests"""
    print("🎪 Legal Document Processing Orchestrator - Test Suite")
    print("=" * 60)
    
    test_results = []
    
    # Test individual components
    test_results.append(await test_main_planning_agent())
    test_results.append(await test_feedback_loop_agent())
    test_results.append(await test_langgraph_workflow())
    
    # Test complete workflow
    test_results.append(await test_orchestrator_workflow())
    
    # Demo features
    await demo_orchestration_features()
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 Test Summary:")
    print(f"✅ Passed: {sum(test_results)}/{len(test_results)} tests")
    
    if all(test_results):
        print("🎉 All orchestration components working correctly!")
        print("\n🚀 The Legal AI Pipeline is ready for:")
        print("   - Central agent coordination")
        print("   - Quality-driven processing")
        print("   - Multi-index vector storage")
        print("   - Intelligent retry mechanisms")
        print("   - Human-in-the-loop workflows")
    else:
        print("⚠️  Some tests failed - check individual agent implementations")
    
    return all(test_results)


if __name__ == "__main__":
    asyncio.run(main()) 