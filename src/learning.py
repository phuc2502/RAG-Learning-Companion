import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from jinja2 import Template

from src.llm import llm_client
from src.store import vector_store
from src.schemas import Quiz, FlashcardSet, QuizQuestion, Flashcard

logger = logging.getLogger("RAG.Learning")


def load_template(template_name: str) -> Template:
    """Load a specific Jinja2 template from the prompts directory."""
    path = Path(__file__).resolve().parent / "prompts" / template_name
    try:
        with open(path, "r", encoding="utf-8") as f:
            return Template(f.read())
    except Exception as e:
        logger.error(f"Failed to load template '{template_name}': {e}")
        raise e


def get_document_raw_text(file_name: str) -> str:
    """Helper to retrieve all indexed chunks for a file and concatenate them in order."""
    try:
        records, _ = vector_store.client.scroll(
            collection_name=vector_store.collection_name,
            limit=1000,
            with_payload=True,
            with_vectors=False,
            scroll_filter=vector_store.client.scroll_filter if hasattr(vector_store.client, 'scroll_filter') else None
        )
        
        file_chunks = []
        for r in records:
            if r.payload and r.payload.get("source_file") == file_name:
                file_chunks.append(r.payload)
                
        if not file_chunks:
            return ""
            
        # Sort chunks by their chunk_index to reconstruct document order
        file_chunks.sort(key=lambda x: x.get("chunk_index", 0))
        return "\n\n".join([c.get("text", "") for c in file_chunks])
    except Exception as e:
        logger.error(f"Failed to fetch text for document '{file_name}': {e}")
        return ""


def generate_summary(file_name: str, detailed: bool = True) -> str:
    """
    Generate an intelligent summary of a document.
    Uses a hierarchical approach:
    1. Summarize chunk blocks.
    2. Synthesize summaries into a final clean executive summary report.
    """
    logger.info(f"Generating summary for document '{file_name}' (detailed={detailed})...")
    
    # 1. Fetch document chunks
    try:
        records, _ = vector_store.client.scroll(
            collection_name=vector_store.collection_name,
            limit=1000,
            with_payload=True,
            with_vectors=False
        )
    except Exception as e:
        logger.error(f"Could not retrieve chunks for summarization: {e}")
        return "Lỗi: Không kết nối được cơ sở dữ liệu."

    file_chunks = [r.payload for r in records if r.payload and r.payload.get("source_file") == file_name]
    if not file_chunks:
        return f"Tài liệu '{file_name}' chưa được nạp vào hệ thống. Vui lòng index tài liệu trước."

    # Sort by chunk_index
    file_chunks.sort(key=lambda x: x.get("chunk_index", 0))
    
    # If document is tiny, summarize in one go
    if len(file_chunks) <= 2:
        combined_text = "\n\n".join([c.get("text", "") for c in file_chunks])
        chunk_tmpl = load_template("summary_chunk.jinja2")
        prompt = chunk_tmpl.render(text=combined_text)
        return llm_client.generate_text(prompt, temperature=0.2)

    # 2. Segment chunks into groups (e.g. groups of 4 chunks) to prevent token limits
    chunk_group_size = 4 if detailed else 8
    grouped_chunks = []
    current_group = []
    
    for c in file_chunks:
        current_group.append(c.get("text", ""))
        if len(current_group) >= chunk_group_size:
            grouped_chunks.append("\n\n".join(current_group))
            current_group = []
    if current_group:
        grouped_chunks.append("\n\n".join(current_group))

    # Summarize each group
    group_summaries = []
    chunk_tmpl = load_template("summary_chunk.jinja2")
    
    for i, group_text in enumerate(grouped_chunks):
        logger.info(f"Summarizing chunk group {i+1}/{len(grouped_chunks)}...")
        prompt = chunk_tmpl.render(text=group_text)
        summary = llm_client.generate_text(prompt, temperature=0.1, max_tokens=600)
        group_summaries.append(summary)

    # 3. Synthesize the final report
    doc_tmpl = load_template("summary_document.jinja2")
    final_prompt = doc_tmpl.render(chunk_summaries=group_summaries)
    
    logger.info("Synthesizing final executive summary report...")
    final_summary = llm_client.generate_text(final_prompt, temperature=0.3, max_tokens=2000)
    return final_summary


def generate_quiz(text: str, num_questions: int = 5) -> Quiz:
    """Generates an interactive, structured multiple-choice quiz from raw text."""
    logger.info(f"Generating structured quiz with {num_questions} questions...")
    
    if not text.strip():
        # Return an empty Quiz if text is empty
        return Quiz(questions=[])

    # Crop text if it is excessively long to prevent token overflow
    max_char_len = 15000
    if len(text) > max_char_len:
        text = text[:max_char_len] + "\n[Văn bản bị cắt ngắn do giới hạn kích thước]"

    template = load_template("quiz.jinja2")
    prompt = template.render(text=text, num_questions=num_questions)
    
    try:
        quiz = llm_client.generate_structured(prompt, response_schema=Quiz, temperature=0.3)
        return quiz
    except Exception as e:
        logger.error(f"Quiz generation structured output parsing failed: {e}. Returning mock.")
        # Fallback to general structured mock in client
        return llm_client.generate_structured(prompt, response_schema=Quiz)


def generate_flashcards(text: str, num_flashcards: int = 5) -> FlashcardSet:
    """Generates a structured flashcard set from raw text."""
    logger.info(f"Generating structured flashcards with {num_flashcards} flashcards...")
    
    if not text.strip():
        return FlashcardSet(flashcards=[])

    max_char_len = 15000
    if len(text) > max_char_len:
        text = text[:max_char_len] + "\n[Văn bản bị cắt ngắn do giới hạn kích thước]"

    template = load_template("flashcards.jinja2")
    prompt = template.render(text=text, num_flashcards=num_flashcards)
    
    try:
        flashcard_set = llm_client.generate_structured(prompt, response_schema=FlashcardSet, temperature=0.4)
        return flashcard_set
    except Exception as e:
        logger.error(f"Flashcard generation structured output parsing failed: {e}. Returning mock.")
        return llm_client.generate_structured(prompt, response_schema=FlashcardSet)
