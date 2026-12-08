"""Request/response models shared by the kernel-side client and the FastAPI service."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class Action(str, Enum):
    explain = "explain"
    debug = "debug"
    optimize = "optimize"
    generate = "generate"


class CellInfo(BaseModel):
    index: Optional[int] = Field(None, description="Execution count (In[n]) if known")
    source: str


class VariableInfo(BaseModel):
    name: str
    type: str
    summary: str = ""


class EnvironmentInfo(BaseModel):
    python: str = ""
    torch: Optional[str] = None
    rocm: Optional[str] = None
    accelerator: str = "cpu"
    device_name: Optional[str] = None
    packages: dict[str, str] = Field(default_factory=dict)


class NotebookContext(BaseModel):
    """Everything the extension collects from the kernel for one request."""

    previous_cells: list[CellInfo] = Field(default_factory=list)
    variables: list[VariableInfo] = Field(default_factory=list)
    last_error: Optional[str] = None
    environment: EnvironmentInfo = Field(default_factory=EnvironmentInfo)


class AssistRequest(BaseModel):
    action: Action
    code: str = Field("", description="The selected cell's source")
    instruction: str = Field("", description="Free-form user instruction")
    context: NotebookContext = Field(default_factory=NotebookContext)


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class AssistResponse(BaseModel):
    id: str
    action: Action
    explanation: str
    code: Optional[str] = Field(None, description="Proposed code, if any. Never executed by the server.")
    raw: str
    model: str
    backend: str
    usage: Usage = Field(default_factory=Usage)
    latency_ms: float = 0.0
    warnings: list[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    backend: str
    model: str
    lemonade_url: str
    lemonade_reachable: bool
    available_models: list[str] = Field(default_factory=list)
