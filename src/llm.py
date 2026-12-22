import os
import json
import logging
from typing import List, Type, TypeVar, Optional, Any
from pydantic import BaseModel

# Configure logger
logger = logging.getLogger("RAG.LLM")
logging.basicConfig(level=logging.INFO)

# Import API SDKs with graceful fallbacks
try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    logger.warning("google-generativeai is not installed.")

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    logger.warning("openai is not installed.")

from src.config import settings

# Setup API clients if keys are present
if GEMINI_AVAILABLE and settings.GEMINI_API_KEY:
    genai.configure(api_key=settings.GEMINI_API_KEY)
    logger.info("Google Gemini SDK initialized successfully.")
else:
    if not settings.GEMINI_API_KEY:
        logger.warning("GEMINI_API_KEY is not set in environment or .env.")

T = TypeVar("T", bound=BaseModel)


class LLMClient:
    def __init__(self):
        self.provider = settings.LLM_PROVIDER.lower()
        self.openai_client = None
        
        if self.provider == "openai" and OPENAI_AVAILABLE and settings.OPENAI_API_KEY:
            self.openai_client = OpenAI(api_key=settings.OPENAI_API_KEY)
            logger.info("OpenAI SDK initialized successfully.")
        
        # Verify provider keys
        if self._is_gemini_active() and not settings.GEMINI_API_KEY:
            logger.warning("Gemini provider selected but GEMINI_API_KEY is missing. Falling back to OpenAI or Mock.")
            if settings.OPENAI_API_KEY and OPENAI_AVAILABLE:
                self.provider = "openai"
                self.openai_client = OpenAI(api_key=settings.OPENAI_API_KEY)
                logger.info("Switched to OpenAI due to missing Gemini Key.")
            else:
                self.provider = "mock"
                logger.warning("No API keys found. Running in MOCK mode.")
        elif self.provider == "openai" and not settings.OPENAI_API_KEY:
            logger.warning("OpenAI provider selected but OPENAI_API_KEY is missing. Falling back to Gemini or Mock.")
            if settings.GEMINI_API_KEY and GEMINI_AVAILABLE:
                self.provider = "gemini"
                genai.configure(api_key=settings.GEMINI_API_KEY)
                logger.info("Switched to Gemini due to missing OpenAI Key.")
            else:
                self.provider = "mock"
                logger.warning("No API keys found. Running in MOCK mode.")

    def _is_gemini_active(self) -> bool:
        return self.provider == "gemini" and GEMINI_AVAILABLE and settings.GEMINI_API_KEY is not None

    def generate_text(self, prompt: str, temperature: float = 0.2, max_tokens: int = 1500) -> str:
        """Generate a standard text response for a given prompt."""
        if self._is_gemini_active():
            try:
                model = genai.GenerativeModel(settings.GEMINI_MODEL)
                response = model.generate_content(
                    prompt,
                    generation_config=genai.types.GenerationConfig(
                        temperature=temperature,
                        max_output_tokens=max_tokens
                    )
                )
                return response.text
            except Exception as e:
                logger.error(f"Gemini generate_text failed: {e}. Trying OpenAI fallback...")
                if settings.OPENAI_API_KEY and OPENAI_AVAILABLE:
                    self.provider = "openai"
                    self.openai_client = OpenAI(api_key=settings.OPENAI_API_KEY)
                else:
                    return self._mock_generate_text(prompt)

        if self.provider == "openai" and self.openai_client:
            try:
                response = self.openai_client.chat.completions.create(
                    model=settings.OPENAI_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=temperature,
                    max_tokens=max_tokens
                )
                return response.choices[0].message.content or ""
            except Exception as e:
                logger.error(f"OpenAI generate_text failed: {e}")
                return self._mock_generate_text(prompt)

        return self._mock_generate_text(prompt)

    def generate_structured(self, prompt: str, response_schema: Type[T], temperature: float = 0.2) -> T:
        """Generate structured outputs matching a Pydantic Model."""
        if self._is_gemini_active():
            try:
                model = genai.GenerativeModel(settings.GEMINI_MODEL)
                
                # Setup Google structured output configuration
                generation_config = genai.types.GenerationConfig(
                    temperature=temperature,
                    response_mime_type="application/json",
                    response_schema=response_schema
                )
                
                response = model.generate_content(prompt, generation_config=generation_config)
                data = json.loads(response.text)
                return response_schema.model_validate(data)
            except Exception as e:
                logger.error(f"Gemini generate_structured failed: {e}. Trying raw parsing...")
                try:
                    # Retry without structure config but parsing manually
                    model = genai.GenerativeModel(settings.GEMINI_MODEL)
                    response = model.generate_content(prompt + "\nOUTPUT ONLY A VALID JSON ARRAY OR OBJECT CORRESPONDING TO THE SPECIFIED SCHEMA. DO NOT WRITE BACKTICKS OR EXPLAINERS.")
                    text = response.text.strip()
                    if text.startswith("```json"):
                        text = text.split("```json")[1].split("```")[0].strip()
                    elif text.startswith("```"):
                        text = text.split("```")[1].split("```")[0].strip()
                    data = json.loads(text)
                    return response_schema.model_validate(data)
                except Exception as inner_e:
                    logger.error(f"Gemini structured fallback failed: {inner_e}")
                    if settings.OPENAI_API_KEY and OPENAI_AVAILABLE:
                        self.provider = "openai"
                        self.openai_client = OpenAI(api_key=settings.OPENAI_API_KEY)
                    else:
                        return self._mock_generate_structured(response_schema)

        if self.provider == "openai" and self.openai_client:
            try:
                response = self.openai_client.beta.chat.completions.parse(
                    model=settings.OPENAI_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    response_format=response_schema,
                    temperature=temperature
                )
                return response.choices[0].message.parsed  # type: ignore
            except Exception as e:
                logger.error(f"OpenAI generate_structured failed: {e}. Attempting manual fallback...")
                try:
                    response = self.openai_client.chat.completions.create(
                        model=settings.OPENAI_MODEL,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=temperature
                    )
                    text = response.choices[0].message.content or ""
                    if "```json" in text:
                        text = text.split("```json")[1].split("```")[0].strip()
                    elif "```" in text:
                        text = text.split("```")[1].split("```")[0].strip()
                    data = json.loads(text)
                    return response_schema.model_validate(data)
                except Exception as inner_e:
                    logger.error(f"OpenAI structured fallback failed: {inner_e}")
                    return self._mock_generate_structured(response_schema)

        return self._mock_generate_structured(response_schema)

    def generate_embedding(self, text: str) -> List[float]:
        """Generate a dense vector embedding (default dimension 768 for Gemini, 1536 for OpenAI, 384 for Local Sentence-Transformers)."""
        if self._is_gemini_active():
            try:
                result = genai.embed_content(
                    model="models/text-embedding-004",
                    contents=text,
                    task_type="retrieval_document"
                )
                return result["embedding"]
            except Exception as e:
                logger.error(f"Gemini generate_embedding failed: {e}")
        
        if self.provider == "openai" and self.openai_client:
            try:
                response = self.openai_client.embeddings.create(
                    input=[text],
                    model="text-embedding-3-small"
                )
                return response.data[0].embedding
            except Exception as e:
                logger.error(f"OpenAI generate_embedding failed: {e}")

        # Fallback to local HuggingFace embedding if available
        try:
            from sentence_transformers import SentenceTransformer
            logger.info("Initializing local SentenceTransformer ('all-MiniLM-L6-v2') for embedding generation...")
            model = SentenceTransformer("all-MiniLM-L6-v2")
            emb = model.encode(text).tolist()
            return emb
        except Exception as e:
            logger.warning(f"Local SentenceTransformer embedding failed or not installed: {e}")
            
        # Return a deterministic mock vector if everything else fails
        logger.warning("Using mock embedding generator (not suitable for real search).")
        return [0.1 * (i % 5) for i in range(384)]

    # --- MOCK GENERATORS FOR OFFLINE / NO-KEY TESTING ---
    
    def _mock_generate_text(self, prompt: str) -> str:
        logger.info("Executing mock generate_text")
        if "CÂU HỎI CỦA NGƯỜI DÙNG" in prompt or "question" in prompt:
            return """### Kết quả trả lời thử nghiệm (Chế độ Mock)
Hệ thống hiện đang chạy ở chế độ **Mock (Không có API Key hoặc ngoại tuyến)**.

Dưới đây là một số thông tin giả lập về RAG (Retrieval-Augmented Generation):
1. **RAG** kết hợp sức mạnh của việc tìm kiếm thông tin từ kho lưu trữ dữ liệu ngoài (Retrieval) với mô hình sinh ngôn ngữ lớn (LLM).
2. Quy trình bao gồm: Ingest tài liệu -> Chunking -> Embedding -> Lưu trữ Vector -> Truy vấn -> Reranking -> Sinh câu trả lời kèm trích dẫn nguồn.
3. Việc cấu hình API Key chính xác trong file `.env` sẽ giúp bạn kết nối trực tiếp với mô hình AI mạnh mẽ để nhận được phản hồi chính xác thực tế từ tài liệu của bạn!"""
        return "Mô phỏng: Kết quả sinh văn bản từ Mock LLM."

    def _mock_generate_structured(self, response_schema: Type[T]) -> T:
        logger.info(f"Executing mock generate_structured for schema: {response_schema.__name__}")
        
        # Determine which schema we are validating and construct a plausible mock
        name = response_schema.__name__.lower()
        if "quiz" in name:
            data = {
                "questions": [
                    {
                        "question": "Mục đích chính của Retrieval-Augmented Generation (RAG) là gì?",
                        "options": {
                            "A": "Huấn luyện lại mô hình ngôn ngữ từ đầu với chi phí siêu rẻ.",
                            "B": "Cải thiện câu trả lời của LLM bằng cách tích hợp thông tin từ kho dữ liệu ngoài.",
                            "C": "Thay thế hoàn toàn bộ nhớ cache của trình duyệt web.",
                            "D": "Tự động dịch thuật tài liệu sang 100 ngôn ngữ khác nhau."
                        },
                        "correct_answer": "B",
                        "explanation": "RAG hoạt động bằng cách truy xuất các phân đoạn văn bản có liên quan từ cơ sở dữ liệu vector ngoài và đưa vào ngữ cảnh của LLM để tạo ra câu trả lời chính xác, tránh hiện tượng ảo tưởng (hallucination)."
                    },
                    {
                        "question": "Trong hệ thống RAG, cơ sở dữ liệu Vector Database (như Qdrant) dùng để làm gì?",
                        "options": {
                            "A": "Lưu trữ tài liệu thô định dạng PDF để hiển thị cho người dùng tải về.",
                            "B": "Thực hiện tính toán đồ họa 3D trên giao diện người dùng.",
                            "C": "Lưu trữ và thực hiện tìm kiếm ngữ nghĩa nhanh chóng trên các vector embedding.",
                            "D": "Chạy các script đánh giá chất lượng bằng Python."
                        },
                        "correct_answer": "C",
                        "explanation": "Vector database lưu trữ các biểu diễn số (embeddings) của các chunk văn bản, cho phép tính toán khoảng cách cosine để tìm ra các chunk có nội dung gần nhất với câu hỏi truy vấn."
                    }
                ]
            }
        elif "flashcard" in name:
            data = {
                "flashcards": [
                    {
                        "front": "Định nghĩa: RAG là viết tắt của từ gì?",
                        "back": "Retrieval-Augmented Generation (Thế hệ tăng cường truy xuất)."
                    },
                    {
                        "front": "Vai trò của Reranking trong RAG?",
                        "back": "Sắp xếp lại các phân đoạn tài liệu được trả về bởi tìm kiếm ban đầu dựa trên mức độ phù hợp sâu sắc hơn, giúp đưa thông tin quan trọng nhất lên đầu cho LLM đọc."
                    },
                    {
                        "front": "Vector Embedding là gì?",
                        "back": "Một biểu diễn số học dưới dạng mảng các số thực của một từ, cụm từ hoặc đoạn văn bản biểu thị ý nghĩa ngữ nghĩa của nó."
                    }
                ]
            }
        else:
            data = {}
            
        return response_schema.model_validate(data)


# Singleton LLM instance
llm_client = LLMClient()
