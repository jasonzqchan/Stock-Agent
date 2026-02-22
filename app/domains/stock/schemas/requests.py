from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    query: str = Field(..., description="User question")
    market: str | None = Field(default=None, description="US | HK | CN_SH | CN_SZ")


class IngestPathRequest(BaseModel):
    path: str
