from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional


class ChunkMetadata(BaseModel):
    source_file: str = Field(..., description="Tên file tài liệu gốc")
    page_number: int = Field(..., description="Số trang chứa phân đoạn")
    chunk_index: int = Field(..., description="Chỉ mục của phân đoạn trong tài liệu")
    total_chunks: int = Field(..., description="Tổng số phân đoạn của tài liệu")
    extra_info: Dict[str, Any] = Field(default_factory=dict, description="Metadata bổ sung")


class SourceNode(BaseModel):
    source_file: str
    page_number: int
    text: str
    score: float


class QueryRequest(BaseModel):
    query: str = Field(..., example="Hệ thống RAG hoạt động như thế nào?")
    file_name: Optional[str] = Field(None, description="Lọc tìm kiếm theo tên file tài liệu")
    page_start: Optional[int] = Field(None, description="Lọc trang bắt đầu")
    page_end: Optional[int] = Field(None, description="Lọc trang kết thúc")
    limit: Optional[int] = Field(None, description="Số lượng kết quả cần lấy")


class QueryResponse(BaseModel):
    query: str
    answer: str
    sources: List[SourceNode]
    expanded_query: Optional[str] = None


class QuizQuestion(BaseModel):
    question: str = Field(..., description="Câu hỏi trắc nghiệm")
    options: Dict[str, str] = Field(..., description="4 lựa chọn A, B, C, D")
    correct_answer: str = Field(..., description="Đáp án đúng (A, B, C, hoặc D)")
    explanation: str = Field(..., description="Giải thích chi tiết đáp án đúng")


class Quiz(BaseModel):
    questions: List[QuizQuestion]


class Flashcard(BaseModel):
    front: str = Field(..., description="Mặt trước của thẻ nhớ (Câu hỏi/Thuật ngữ)")
    back: str = Field(..., description="Mặt sau của thẻ nhớ (Câu trả lời/Ý nghĩa)")


class FlashcardSet(BaseModel):
    flashcards: List[Flashcard]


class SummaryRequest(BaseModel):
    file_name: str = Field(..., description="Tên file tài liệu cần tóm tắt")
    detailed: bool = Field(True, description="Tóm tắt chi tiết (true) hay ngắn gọn (false)")


class SummaryResponse(BaseModel):
    file_name: str
    summary: str
    pages_processed: int
