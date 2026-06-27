from pydantic import BaseModel, Field
from typing import List, Dict, Any, Tuple


class WorkerPath(BaseModel):
    """A worker's planned route."""
    final_path: List[List[int]] = Field(default_factory=list, description="Route as list of [x, y, t]")
    explanation: str = Field("", description="Reasoning behind the path")


class AgreementResponse(BaseModel):
    """Worker's response to a reroute proposal."""
    agreement: bool = Field(..., description="Whether the worker accepts the rerouted path")
    feedback: str = Field(..., description="Reasoning for the decision")


class PathReroutePlan(BaseModel):
    """Coordinator's reroute proposal for two overlapping workers."""
    first_worker_id: str = Field(..., description="Worker ID for the first rerouted path")
    first_rerouted_path: List[List[int]] = Field(..., description="Rerouted path for first worker as list of [x, y, t]")
    second_worker_id: str = Field(..., description="Worker ID for the second rerouted path")
    second_rerouted_path: List[List[int]] = Field(..., description="Rerouted path for second worker as list of [x, y, t]")
    first_incentive: str = Field("", description="Incentive message for first worker")
    second_incentive: str = Field("", description="Incentive message for second worker")
    explanation: str = Field("", description="How the rerouting reduces overlap")


class Metrics(BaseModel):
    """Solution quality metrics."""
    covered_count: int = Field(0, description="Unique (x,y,t) cells covered")
    entropy: float = Field(0.0, description="Hierarchical entropy of coverage")
    objective: float = Field(0.0, description="Composite: (coverage + entropy) / 2")
    cost: float = Field(0.0, description="Total budget cost")

    def __str__(self):
        return (f"Metrics(covered={self.covered_count}, entropy={self.entropy:.3f}, "
                f"obj={self.objective:.3f}, cost={self.cost:.1f})")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "covered_count": self.covered_count,
            "entropy": self.entropy,
            "objective": self.objective,
            "cost": self.cost,
        }
