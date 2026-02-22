import logging

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from app.domains.stock.api.dependencies import get_api_handler
from app.domains.stock.api.handlers import ApiHandler
from app.domains.stock.schemas.requests import AskRequest, IngestPathRequest
from app.domains.stock.schemas.responses import AskResponse, HealthResponse, IngestResponse

router = APIRouter()
logger = logging.getLogger("app.routes")

@router.get("/health", response_model=HealthResponse)
def health() -> dict:
    return {"status": "ok"}


@router.post("/ask", response_model=AskResponse)
def ask(request: AskRequest, handler: ApiHandler = Depends(get_api_handler)) -> dict:
    try:
        return handler.ask(request.query, market=request.market)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Ask failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/ingest/upload", response_model=IngestResponse)
def ingest_upload(file: UploadFile = File(...), handler: ApiHandler = Depends(get_api_handler)) -> dict:
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")

    content = file.file.read()
    try:
        return handler.ingest_upload(file.filename, content)
    except Exception as exc:
        logger.exception("Upload ingest failed")
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/ingest/path", response_model=IngestResponse)
def ingest_from_path(
    request: IngestPathRequest,
    handler: ApiHandler = Depends(get_api_handler),
) -> dict:
    try:
        return handler.ingest_path(request.path)
    except Exception as exc:
        logger.exception("Path ingest failed")
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/knowledge-base/stats")
def get_knowledge_base_stats(handler: ApiHandler = Depends(get_api_handler)) -> dict:
    """Get statistics about the knowledge base (vector store)."""
    try:
        return handler.get_knowledge_base_stats()
    except Exception as exc:
        logger.exception("Failed to get knowledge base stats")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.delete("/knowledge-base/clear")
def clear_knowledge_base(handler: ApiHandler = Depends(get_api_handler)) -> dict:
    """Clear all documents from the knowledge base."""
    try:
        return handler.clear_knowledge_base()
    except Exception as exc:
        logger.exception("Failed to clear knowledge base")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
