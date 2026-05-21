from fastapi import APIRouter
from app.services.rag_pipeline import rag_pipeline

router = APIRouter()

@router.post("/query")
async def query_endpoint(payload: dict):
    query = payload.get("query")
    response = await rag_pipeline(query)
    return {"response": response}