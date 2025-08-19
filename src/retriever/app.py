import os
from dotenv import load_dotenv
from typing import List, Dict, Optional

from sentence_transformers import SentenceTransformer
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .hybrid_qdrant import HybridStore, EmbeddingBackends

from src.shared.logger import get_logger, full_log
logger = get_logger("retriever/app.py")

class RetrieveRequest(BaseModel):
    query: str
    user_id: int

class RetrieveResponse(BaseModel):
    hits: List

class UpsertRequest(BaseModel):
    user_id: int
    texts: List[str]
    payloads: List[Dict]

class UpsertResponse(BaseModel):
    success: bool

class ClearRequest(BaseModel):
    user_id: int

class ClearResponse(BaseModel):
    success: bool
    empty: bool

class DeleteFileRequest(BaseModel):
    user_id: int
    file_name: str

class DeleteFileResponse(BaseModel):
    success: bool
    empty: bool

class ListFilesRequest(BaseModel):
    user_id: int

class ListFilesResponse(BaseModel):
    file_names: List[str]

app = FastAPI(title="RAG Retriever")

load_dotenv()

QDRANT_HOST = os.getenv("QDRANT_HOST")
QDRANT_PORT = os.getenv("QDRANT_PORT")
COLLECTION = os.getenv("COLLECTION")
indexer = HybridStore(host=QDRANT_HOST, port=QDRANT_PORT, collection=COLLECTION)

emb = EmbeddingBackends.build()

@app.post("/retrieve", response_model=RetrieveResponse)
async def retrieve(req: RetrieveRequest):
    try:
        hits = indexer.query_hybrid_rrf(req.query, emb, owner=req.user_id)
        return RetrieveResponse(hits=hits)
    except Exception as e:
        full_log(logger=logger, where="/retrieve")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/upsert", response_model=UpsertResponse)
async def upsert(req: UpsertRequest):
    try:
        indexer.upsert_chunks(owner=req.user_id, texts=req.texts, payloads=req.payloads, emb=emb)
        return UpsertResponse(success=True)
    except Exception as e:
        full_log(logger=logger, where="/upsert")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/clear", response_model=ClearResponse)
async def clear(req: ClearRequest):
    try:
        empty = indexer.delete_owner_data(owner=req.user_id)
        return ClearResponse(success=True, empty=empty)
    except Exception as e:
        full_log(logger=logger, where="/clear")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/delete_file", response_model=DeleteFileResponse)
async def delete_file(req: DeleteFileRequest):
    try:
        empty = indexer.delete_owner_data(owner=req.user_id, doc_id=req.file_name)
        return DeleteFileResponse(success=True, empty=empty)
    except Exception as e:
        full_log(logger=logger, where="/drop")
        raise HTTPException(status_code=500, detail=str(e))
    
@app.post("/drop", response_model=ClearResponse)
async def drop(req: ClearRequest):
    try:
        indexer.clear_collection()
        return ClearResponse(success=True, empty=False)
    except Exception as e:
        full_log(logger=logger, where="/drop")
        raise HTTPException(status_code=500, detail=str(e))
    
@app.post("/list_files", response_model=ListFilesResponse)
async def list_files(req: ListFilesRequest):
    try:
        file_names = indexer.inspect_collection(owner=req.user_id)
        return ListFilesResponse(file_names=file_names)
    except Exception as e:
        full_log(logger=logger, where="/list_files")
        raise HTTPException(status_code=500, detail=str(e))
