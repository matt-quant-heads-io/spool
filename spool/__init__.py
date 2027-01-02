"""Run a task with Swarm, or build a custom agent loop with swarm()."""

from .api import Swarm, TaskResult
from .compute import VLLM, Compute, Inference, Local, ModelOptions
from .config import Committee, Debate, Hierarchical, PeerToPeer, Recursive, Relay
from .gpu import HuggingFace, Vast
from .harness import Harness, PolymarketHarness, swarm, tool
from .market_task import PolymarketTask
from .task import Task

__all__ = [
    "ModelOptions",
    "VLLM",
    "Committee",
    "Compute",
    "Debate",
    "Harness",
    "Hierarchical",
    "HuggingFace",
    "Inference",
    "Local",
    "PeerToPeer",
    "PolymarketHarness",
    "PolymarketTask",
    "Recursive",
    "Relay",
    "Swarm",
    "Task",
    "TaskResult",
    "Vast",
    "swarm",
    "tool",
]
