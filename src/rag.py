import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from jinja2 import Template

from src.config import settings
from src.llm import llm_client
from src.store import vector_store
from src.filters import build_qdrant_filter
from src.schemas import SourceNode, QueryResponse

logger = logging.getLogger("RAG.Core")

# Initialize FlashRank Ranker lazily to avoid startup delays
_flashrank_ranker = None


def get_reranker():
    """Lazily load the FlashRank reranking engine to save resources."""
    global _flashrank_ranker
    if _flashrank_ranker is None and settings.ENABLE_RERANKING:
        try:
            from flashrank import Ranker
            cache_dir = str(settings.STORAGE_DIR / "flashrank")
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            logger.info(f"Initializing FlashRank Ranker using model '{settings.RERANKING_MODEL}'...")
            _flashrank_ranker = Ranker(model_name=settings.RERANKING_MODEL, cache_dir=cache_dir)
            logger.info("FlashRank initialized successfully.")
        except Exception as e:
            logger.error(f"Failed to initialize FlashRank: {e}. Reranking will be disabled.")
            settings.ENABLE_RERANKING = False
    return _flashrank_ranker


def rewrite_query(original_query: str) -> str:
    """Uses LLM to expand or optimize the search query to improve retrieval coverage."""
    if llm_client.provider == "mock":
        return original_query

    prompt = f"""Bạn là một chuyên gia tối ưu hóa truy vấn tìm kiếm cho hệ thống RAG. 
Hãy phân tích câu hỏi gốc dưới đây và viết lại một phiên bản câu hỏi mở rộng, tối ưu hơn bằng tiếng Việt để tìm kiếm ngữ nghĩa đạt hiệu quả cao nhất.
- Thêm các từ đồng nghĩa hoặc thuật ngữ liên quan.
- Loại bỏ các từ thừa mang tính chất hội thoại.
- Chỉ trả về duy nhất chuỗi câu hỏi được tối ưu hóa, không viết thêm bất kỳ từ dẫn dắt nào.

CÂU HỎI GỐC: "{original_query}"

CÂU HỎI TỐI ƯU HÓA:"""
    try:
        expanded = llm_client.generate_text(prompt, temperature=0.1, max_tokens=150).strip()
        logger.info(f"Query Expanded: '{original_query}' -> '{expanded}'")
        return expanded if expanded else original_query
    except Exception as e:
        logger.error(f"Failed to expand query: {e}")
        return original_query


def load_answer_template() -> Template:
    """Load the answer prompt template from the prompts directory."""
    template_path = Path(__file__).resolve().parent / "prompts" / "answer.jinja2"
    try:
        with open(template_path, "r", encoding="utf-8") as f:
            return Template(f.read())
    except Exception as e:
        logger.error(f"Failed to read answer template: {e}. Using raw backup.")
        return Template("Trả lời câu hỏi: {{ question }} dựa trên: {% for doc in context_list %}{{ doc.text }}{% endfor %}")


def run_rag_pipeline(
    query: str,
    file_name: Optional[str] = None,
    page_start: Optional[int] = None,
    page_end: Optional[int] = None,
    limit: Optional[int] = None
) -> QueryResponse:
    """
    Runs the complete Retrieval-Augmented Generation (RAG) pipeline:
    1. Query rewriting/expansion.
    2. Retrieval from Qdrant with optional filters.
    3. FlashRank reranking (if enabled).
    4. Construct final prompt and get generation.
    """
    logger.info(f"Executing RAG pipeline for query: '{query}'")
    
    # 1. Expand query to boost retrieval coverage
    search_query = rewrite_query(query)
    
    # 2. Embed the query and retrieve initial document nodes
    query_vector = llm_client.generate_embedding(search_query)
    qdrant_filter = build_qdrant_filter(file_name, page_start, page_end)
    
    # Retrieve more documents than limit if reranking is enabled
    retrieval_limit = limit or settings.RETRIEVAL_LIMIT
    initial_limit = retrieval_limit * 3 if settings.ENABLE_RERANKING else retrieval_limit
    
    raw_hits = vector_store.search(
        vector=query_vector,
        limit=initial_limit,
        query_filter=qdrant_filter
    )
    
    if not raw_hits:
        logger.warning("No relevant chunks retrieved from the vector database.")
        return QueryResponse(
            query=query,
            answer="Tôi không tìm thấy bất kỳ tài liệu hoặc thông tin liên quan nào trong hệ thống cơ sở dữ liệu hiện tại để trả lời câu hỏi của bạn.",
            sources=[],
            expanded_query=search_query
        )

    # 3. Apply Reranking using FlashRank
    final_hits = []
    if settings.ENABLE_RERANKING and len(raw_hits) > 1:
        ranker = get_reranker()
        if ranker:
            try:
                passages = []
                for i, hit in enumerate(raw_hits):
                    passages.append({
                        "id": i,
                        "text": hit["text"],
                        "meta": hit["payload"]
                    })
                
                rerank_req = {
                    "query": query,
                    "passages": passages
                }
                
                # Perform the actual rerank
                # Flashrank returns sorted list of dicts: [{'id': ..., 'score': ..., 'text': ..., 'meta': ...}]
                reranked = ranker.rerank(rerank_req)
                
                # Take the top elements up to the requested retrieval_limit
                for r in reranked[:retrieval_limit]:
                    final_hits.append({
                        "text": r["text"],
                        "score": float(r["score"]),
                        "payload": r["meta"]
                    })
                logger.info(f"FlashRank completed. Sorted {len(raw_hits)} hits down to {len(final_hits)} hits.")
            except Exception as e:
                logger.error(f"Reranking execution failed: {e}. Falling back to default Qdrant scoring.")
                final_hits = raw_hits[:retrieval_limit]
        else:
            final_hits = raw_hits[:retrieval_limit]
    else:
        final_hits = raw_hits[:retrieval_limit]

    # Convert hits to SourceNode format
    sources = []
    context_list = []
    for hit in final_hits:
        payload = hit["payload"] or {}
        source_file = payload.get("source_file", "Không rõ")
        page_num = payload.get("page_number", 0)
        
        node = SourceNode(
            source_file=source_file,
            page_number=page_num,
            text=hit["text"],
            score=hit["score"]
        )
        sources.append(node)
        
        # Format for Jinja2 template rendering
        context_list.append({
            "source_file": source_file,
            "page_number": page_num,
            "text": hit["text"],
            "score": hit["score"]
        })

    # 4. Prompt compilation
    template = load_answer_template()
    prompt = template.render(
        context_list=context_list,
        question=query
    )

    # 5. LLM Answer generation
    logger.info("Generating final answer from LLM...")
    answer = llm_client.generate_text(prompt, temperature=0.2, max_tokens=2000)
    
    return QueryResponse(
        query=query,
        answer=answer,
        sources=sources,
        expanded_query=search_query
    )
