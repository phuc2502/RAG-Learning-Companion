import json
import logging
from pathlib import Path
from typing import Union
from src.schemas import Quiz, FlashcardSet

logger = logging.getLogger("RAG.Export")


def export_summary_to_markdown(file_name: str, summary_text: str, output_path: Path) -> Path:
    """Exports a generated summary into an elegant Markdown file."""
    try:
        content = f"""# Tóm tắt tài liệu: {file_name}

> **Lưu ý**: Bản tóm tắt này được tạo tự động bởi hệ thống AI học tập thông minh dựa trên các phần cốt lõi của tài liệu gốc.

{summary_text}

---
*Tạo ngày: 2026-05-29 | Công cụ đắc lực hỗ trợ tự học RAG*
"""
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(content)
        logger.info(f"Summary successfully exported to {output_path}")
        return output_path
    except Exception as e:
        logger.error(f"Failed to export summary: {e}")
        raise e


def export_quiz_to_markdown(document_name: str, quiz: Quiz, output_path: Path) -> Path:
    """
    Exports a structured quiz into Markdown format.
    Uses HTML `<details>` and `<summary>` tags to hide answers and explanations.
    This creates an interactive, professional self-study sheet!
    """
    try:
        content = f"""# Đề trắc nghiệm tự học: {document_name}

Hãy thử sức tự trả lời các câu hỏi dưới đây trước khi bấm mở xem đáp án và giải thích chi tiết!

---

"""
        for i, q in enumerate(quiz.questions):
            content += f"### Câu {i+1}: {q.question}\n\n"
            for label, option in q.options.items():
                content += f"- **{label}**. {option}\n"
            
            content += f"""
<details>
  <summary>🔑 Xem Đáp án & Giải thích chi tiết</summary>
  <p>
    <strong>Đáp án chính xác:</strong> <span style="color:green; font-weight:bold;">{q.correct_answer}</span>
  </p>
  <p>
    <strong>Giải thích:</strong> {q.explanation}
  </p>
</details>

---

"""
        content += "\n*Chúc các bạn ôn tập tốt và đạt kết quả cao!*"
        
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(content)
        logger.info(f"Quiz successfully exported to {output_path}")
        return output_path
    except Exception as e:
        logger.error(f"Failed to export quiz: {e}")
        raise e


def export_flashcards_to_markdown(document_name: str, flashcards_set: FlashcardSet, output_path: Path) -> Path:
    """
    Exports flashcards into a beautiful study guide.
    Uses grid-like tables or folding blocks for quick review.
    """
    try:
        content = f"""# Bộ Thẻ Nhớ Học Tập (Flashcards): {document_name}

Mẹo ôn tập: Hãy đọc câu hỏi ở **Mặt trước (Front)**, tự nhẩm câu trả lời rồi mở **Mặt sau (Back)** để so khớp kiến thức!

---

"""
        for i, f in enumerate(flashcards_set.flashcards):
            content += f"""### Thẻ số {i+1}

| Mặt Trước (Front) |
| :--- |
| **{f.front}** |

<details>
  <summary>👁️ Lật Mặt Sau (Back) để xem đáp án</summary>
  <p style="padding: 10px; background-color: #f6f8fa; border-left: 5px solid #2ea44f; border-radius: 4px;">
    {f.back}
  </p>
</details>

---

"""
        content += "\n*Lặp lại ngắt quãng (Spaced Repetition) với bộ thẻ này sẽ giúp bạn ghi nhớ cực lâu!*"
        
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(content)
        logger.info(f"Flashcards successfully exported to {output_path}")
        return output_path
    except Exception as e:
        logger.error(f"Failed to export flashcards: {e}")
        raise e
