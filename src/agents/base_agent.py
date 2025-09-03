from typing import Dict, Any, Optional
from pydantic import BaseModel, Field
from langchain_core.agents import AgentAction, AgentFinish
from langchain_core.messages import BaseMessage
import opentelemetry.trace as trace
from opentelemetry.trace import Status, StatusCode
from prometheus_client import Counter, Histogram, CollectorRegistry, REGISTRY
import time
from abc import ABC, abstractmethod
import json
import hashlib
import uuid

class AgentState(BaseModel):
    """Base state model for all agents"""
    agent_name: str
    input_data: Dict[str, Any] = Field(default_factory=dict)
    output_data: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None
    metrics: Dict[str, Any] = Field(default_factory=dict)
    checksum: Optional[str] = None
    start_time: Optional[float] = None
    
class BaseAgent(ABC):
    def __init__(self, name: str):
        self.name = name
        self.instance_id = str(uuid.uuid4())[:8]  # Unique instance ID
        self.tracer = trace.get_tracer(name)
        
        # Create unique metric names to avoid collisions
        unique_name = f"{name}_{self.instance_id}"
        
        # Metrics with collision handling
        try:
            self.process_time = Histogram(
                f'{unique_name}_process_time_seconds',
                f'Time spent processing in {name}'
            )
            self.error_counter = Counter(
                f'{unique_name}_errors_total',
                f'Total errors in {name}'
            )
        except ValueError as e:
            # If metrics already exist, create with different registry
            if "Duplicated timeseries" in str(e):
                custom_registry = CollectorRegistry()
                self.process_time = Histogram(
                    f'{name}_process_time_seconds',
                    f'Time spent processing in {name}',
                    registry=custom_registry
                )
                self.error_counter = Counter(
                    f'{name}_errors_total',
                    f'Total errors in {name}',
                    registry=custom_registry
                )
            else:
                raise
        
    def calculate_checksum(self, data: Any) -> str:
        """Calculate checksum for data validation"""
        if isinstance(data, (dict, list)):
            data = json.dumps(data, sort_keys=True)
        return hashlib.sha256(str(data).encode()).hexdigest()
    
    def validate_input(self, state: AgentState) -> bool:
        """Validate input data"""
        if not state.input_data:
            raise ValueError("No input data provided")
        return True
    
    def validate_output(self, state: AgentState) -> bool:
        """Validate output data"""
        if not state.output_data:
            raise ValueError("No output data generated")
        return True
    
    @abstractmethod
    def process(self, state: AgentState) -> AgentState:
        """Process the input and update state"""
        pass
    
    def execute(self, state: AgentState) -> AgentState:
        """Execute the agent with tracing and metrics"""
        with self.tracer.start_as_current_span(f"{self.name}_execute") as span:
            try:
                # Start timing
                state.start_time = time.time()
                
                # Input validation
                self.validate_input(state)
                input_checksum = self.calculate_checksum(state.input_data)
                span.set_attribute("input_checksum", input_checksum)
                
                # Process
                state = self.process(state)
                
                # Output validation
                self.validate_output(state)
                output_checksum = self.calculate_checksum(state.output_data)
                state.checksum = output_checksum
                span.set_attribute("output_checksum", output_checksum)
                
                # Record metrics
                process_time = time.time() - state.start_time
                self.process_time.observe(process_time)
                state.metrics["process_time"] = process_time
                
                span.set_status(Status(StatusCode.OK))
                
            except Exception as e:
                state.error = str(e)
                self.error_counter.inc()
                span.set_status(Status(StatusCode.ERROR), str(e))
                raise
                
            finally:
                if state.metrics:
                    span.set_attribute("metrics", json.dumps(state.metrics))
                    
        return state
    
    def should_retry(self, error: Exception) -> bool:
        """Determine if operation should be retried"""
        # Implement retry logic based on error type
        return True 