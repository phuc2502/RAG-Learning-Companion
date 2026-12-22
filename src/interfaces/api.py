import os
import shutil
import logging
from pathlib import Path
from typing import List, Dict, Any
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from src.config import settings
from src.schemas import QueryRequest, QueryResponse, SummaryRequest, SummaryResponse, Quiz, FlashcardSet
from src.indexing import index_pdf_file
from src.store import vector_store
from src.rag import run_rag_pipeline
from src.learning import generate_summary, generate_quiz, generate_flashcards, get_document_raw_text

# Initialize logger
logger = logging.getLogger("RAG.API")
logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title="RAG Learning Companion API",
    description="Backend REST API cung cấp dịch vụ hỏi đáp RAG, tóm tắt tài liệu tự động và sinh đề trắc nghiệm/flashcards học tập.",
    version="1.0.0"
)

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["General"])
def read_root():
    """Endpoint kiểm tra trạng thái hoạt động của Server."""
    return {
        "status": "healthy",
        "app_name": "RAG Learning Companion API",
        "provider": settings.LLM_PROVIDER,
        "vector_store_mode": settings.QDRANT_MODE
    }


@app.post("/index", tags=["Ingestion"])
async def upload_and_index_file(
    file: UploadFile = File(...),
    chunk_size: int = Form(800),
    chunk_overlap: int = 150
):
    """
    Tải lên tài liệu PDF và tự động phân tách, tạo vector embedding để lưu vào Qdrant.
    """
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Chỉ chấp nhận các tệp định dạng PDF.")

    temp_path = settings.DATA_DIR / file.filename
    try:
        # Write file locally
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        logger.info(f"Received file: {file.filename}. Saving to {temp_path}")
        
        # Index document
        num_chunks = index_pdf_file(temp_path, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        
        return {
            "message": f"Nạp tài liệu thành công!",
            "file_name": file.filename,
            "chunks_created": num_chunks
        }
    except Exception as e:
        logger.error(f"Error during API file ingestion: {e}")
        # Clean up temp file on failure
        if temp_path.exists():
            os.remove(temp_path)
        raise HTTPException(status_code=500, detail=f"Không thể index tài liệu: {str(e)}")


@app.get("/files", tags=["Documents"], response_model=List[str])
def get_indexed_files():
    """
    Trả về danh sách tất cả các tài liệu đã được nạp thành công vào cơ sở dữ liệu.
    """
    try:
        return vector_store.list_indexed_files()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", tags=["RAG QA"], response_model=QueryResponse)
def ask_question(request: QueryRequest):
    """
    Hỏi đáp ngữ nghĩa thông minh dựa trên kho tài liệu đã nạp (RAG Pipeline).
    """
    try:
        response = run_rag_pipeline(
            query=request.query,
            file_name=request.file_name,
            page_start=request.page_start,
            page_end=request.page_end,
            limit=request.limit
        )
        return response
    except Exception as e:
        logger.error(f"Query API failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/generate-summary", tags=["Learning"], response_model=SummaryResponse)
def get_summary(request: SummaryRequest):
    """
    Tạo bản tóm tắt tổng quan chuyên nghiệp của một tài liệu cụ thể.
    """
    try:
        summary_text = generate_summary(request.file_name, detailed=request.detailed)
        
        # Count processed pages
        text = get_document_raw_text(request.file_name)
        pages_count = len(set(text.split("\n\n"))) # Estimate
        
        return SummaryResponse(
            file_name=request.file_name,
            summary=summary_text,
            pages_processed=pages_count
        )
    except Exception as e:
        logger.error(f"Summary API failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/generate-quiz", tags=["Learning"], response_model=Quiz)
def get_quiz(
    file_name: str = Query(..., description="Tên file tài liệu"),
    num_questions: int = Query(5, description="Số lượng câu hỏi")
):
    """
    Tự động biên soạn đề thi trắc nghiệm thông minh từ nội dung tài liệu.
    """
    try:
        text = get_document_raw_text(file_name)
        if not text:
            raise HTTPException(status_code=404, detail="Tài liệu chưa được index hoặc không có nội dung.")
            
        quiz = generate_quiz(text, num_questions=num_questions)
        return quiz
    except Exception as e:
        logger.error(f"Quiz API failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/generate-flashcards", tags=["Learning"], response_model=FlashcardSet)
def get_flashcards(
    file_name: str = Query(..., description="Tên file tài liệu"),
    num_flashcards: int = Query(5, description="Số lượng thẻ nhớ")
):
    """
    Tự động sinh bộ thẻ nhớ học tập (Flashcards) hỗ trợ ghi nhớ sâu.
    """
    try:
        text = get_document_raw_text(file_name)
        if not text:
            raise HTTPException(status_code=404, detail="Tài liệu chưa được index hoặc không có nội dung.")
            
        flashcards = generate_flashcards(text, num_flashcards=num_flashcards)
        return flashcards
    except Exception as e:
        logger.error(f"Flashcard API failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
