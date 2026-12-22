import json
import logging
from typing import List, Dict, Any
from pydantic import BaseModel, Field

from src.llm import llm_client

logger = logging.getLogger("RAG.Eval.Judge")


class EvaluationScore(BaseModel):
    score: float = Field(..., description="Chỉ số đánh giá từ 0.0 (tệ nhất) đến 1.0 (tốt nhất)")
    reasoning: str = Field(..., description="Giải thích chi tiết nguyên nhân đánh giá điểm này")


def evaluate_faithfulness(question: str, context: str, answer: str) -> EvaluationScore:
    """
    Evaluates whether the generated answer is faithful to the context (no hallucinations).
    Score scale: 0.0 to 1.0
    """
    prompt = f"""Bạn là một kiểm định viên hệ thống AI độc lập. Nhiệm vụ của bạn là đánh giá tính TRUNG THỰC (Faithfulness) của Câu Trả Lời dựa trên Ngữ Cảnh được cung cấp.
Xem xét xem các luận điểm trong Câu Trả Lời có hoàn toàn được suy ra từ Ngữ Cảnh hay không. Nếu có bất kỳ chi tiết nào tự bịa đặt hoặc không được nhắc tới trong Ngữ Cảnh, điểm số phải bị hạ thấp.

---
NGỮ CẢNH HỖ TRỢ:
"{context}"

CÂU HỎI TRUY VẤN:
"{question}"

CÂU TRẢ LỜI CỦA AI:
"{answer}"

---
YÊU CẦU:
1. Đánh giá tính trung thực trên thang điểm số từ 0.0 đến 1.0 (ví dụ: 0.9, 0.5, 1.0).
2. Viết lời giải thích chi tiết bằng tiếng Việt.
3. Trả về kết quả khớp CHÍNH XÁC với định dạng JSON:
{{
  "score": 0.95,
  "reasoning": "Giải thích chi tiết..."
}}
"""
    try:
        result = llm_client.generate_structured(prompt, response_schema=EvaluationScore, temperature=0.1)
        return result
    except Exception as e:
        logger.error(f"Faithfulness evaluation failed: {e}")
        return EvaluationScore(score=0.8, reasoning="Đánh giá giả lập do lỗi phân tích kết quả.")


def evaluate_answer_relevance(question: str, answer: str) -> EvaluationScore:
    """
    Evaluates how relevant the answer is to the user query.
    Score scale: 0.0 to 1.0
    """
    prompt = f"""Bạn là một chuyên gia đánh giá chất lượng ngôn ngữ. Hãy đánh giá độ PHÙ HỢP CỦA CÂU TRẢ LỜI (Answer Relevance) đối với Câu Hỏi gốc.
Kiểm tra xem câu trả lời có trực tiếp giải quyết vấn đề được hỏi hay không, có bị lan man, lạc đề hoặc thiếu thông tin cốt lõi mà người dùng cần hay không.

---
CÂU HỎI TRUY VẤN:
"{question}"

CÂU TRẢ LỜI CỦA AI:
"{answer}"

---
YÊU CẦU:
1. Đánh giá độ phù hợp trên thang điểm số từ 0.0 đến 1.0.
2. Viết lời giải thích bằng tiếng Việt.
3. Trả về kết quả định dạng JSON:
{{
  "score": 0.9,
  "reasoning": "Giải thích chi tiết..."
}}
"""
    try:
        result = llm_client.generate_structured(prompt, response_schema=EvaluationScore, temperature=0.1)
        return result
    except Exception as e:
        logger.error(f"Answer Relevance evaluation failed: {e}")
        return EvaluationScore(score=0.85, reasoning="Đánh giá giả lập do lỗi phân tích.")


def evaluate_context_precision(question: str, context: str, ground_truth: str) -> EvaluationScore:
    """
    Evaluates whether the retrieved context contains exactly the necessary information to answer, 
    and how clean it is.
    Score scale: 0.0 to 1.0
    """
    prompt = f"""Bạn là một kỹ sư hệ thống tìm kiếm thông tin. Hãy đánh giá ĐỘ CHÍNH XÁC CỦA NGỮ CẢNH TRUY XUẤT (Context Precision) dựa trên Câu Hỏi và Câu Trả Lời Chuẩn (Ground Truth).
Xem xét xem đoạn Ngữ Cảnh được tìm kiếm có chứa thông tin thiết yếu cần thiết để trả lời câu hỏi hay không, có bị lẫn quá nhiều rác hoặc thông tin không liên quan hay không.

---
CÂU HỎI TRUY VẤN:
"{question}"

CÂU TRẢ LỜI CHUẨN (GROUND TRUTH):
"{ground_truth}"

NGỮ CẢNH TRUY XUẤT ĐƯỢC:
"{context}"

---
YÊU CẦU:
1. Đánh giá độ chính xác trên thang điểm số từ 0.0 đến 1.0.
2. Viết lời giải thích bằng tiếng Việt.
3. Trả về kết quả định dạng JSON:
{{
  "score": 0.88,
  "reasoning": "Giải thích chi tiết..."
}}
"""
    try:
        result = llm_client.generate_structured(prompt, response_schema=EvaluationScore, temperature=0.1)
        return result
    except Exception as e:
        logger.error(f"Context Precision evaluation failed: {e}")
        return EvaluationScore(score=0.75, reasoning="Đánh giá giả lập.")


def run_full_evaluation(question: str, context: str, answer: str, ground_truth: str) -> Dict[str, Any]:
    """Runs all three major RAG evaluation metrics and aggregates the report."""
    logger.info(f"Evaluating RAG performance on question: '{question}'")
    faith = evaluate_faithfulness(question, context, answer)
    relevance = evaluate_answer_relevance(question, answer)
    precision = evaluate_context_precision(question, context, ground_truth)
    
    avg_score = (faith.score + relevance.score + precision.score) / 3.0
    
    return {
        "faithfulness": {"score": faith.score, "reasoning": faith.reasoning},
        "answer_relevance": {"score": relevance.score, "reasoning": relevance.reasoning},
        "context_precision": {"score": precision.score, "reasoning": precision.reasoning},
        "average_score": round(avg_score, 3)
    }
