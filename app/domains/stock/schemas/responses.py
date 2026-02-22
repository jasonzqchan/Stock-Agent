from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str


class AskResponse(BaseModel):
    answer: str
    market: str


class IngestResponse(BaseModel):
    message: str
    chunks_added: int
    path: str
