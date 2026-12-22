import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from src.evaluation.chunking_strategies import (
    fixed_character_chunking,
    token_based_chunking,
    recursive_character_chunking,
    semantic_chunking
)

# Test text for chunking evaluation
SAMPLE_TEXT = """
Retrieval-Augmented Generation (RAG) là một mô hình thiết kế hệ thống AI tiên tiến giúp cải thiện câu trả lời của Mô hình Ngôn ngữ Lớn (LLM) bằng cách tích hợp dữ liệu từ các nguồn tài liệu ngoại vi bên ngoài. 
Quy trình của hệ thống RAG bao gồm nhiều thành phần cốt lõi. Đầu tiên, các tài liệu PDF đầu vào sẽ được nạp thông qua lớp Ingestion và trích xuất nội dung văn bản thuần túy. 
Sau đó, để văn bản có thể vừa vặn với cửa sổ ngữ cảnh của LLM và tối ưu hiệu suất tìm kiếm, văn bản sẽ được phân nhỏ ra thông qua các chiến lược Chunking khác nhau. 
Mỗi phân đoạn văn bản (chunk) này sẽ được mã hóa thành các vector đặc trưng nhiều chiều (Vector Embedding) bằng cách sử dụng các mô hình mã hóa như Gemini Text Embedding. 
Các vector này cùng với thông tin metadata gốc (tên file, số trang) sẽ được lưu trữ một cách hệ thống vào Vector Database chuyên dụng như Qdrant. 
Khi người dùng đưa ra một câu hỏi truy vấn, câu hỏi đó cũng được chuyển đổi thành vector embedding để thực hiện so sánh độ tương đồng cosine và tìm ra các phân đoạn tài liệu phù hợp nhất. 
Để tăng cường chất lượng thông tin, các phân đoạn thô tìm thấy sẽ được sắp xếp lại thông qua công cụ Reranking (ví dụ: FlashRank) để đưa những nội dung có mức độ liên quan cao nhất lên hàng đầu. 
Cuối cùng, LLM sẽ nhận cả câu hỏi của người dùng và các phân đoạn ngữ cảnh chất lượng cao này để tổng hợp nên câu trả lời hoàn chỉnh, chính xác và có nguồn trích dẫn rõ ràng, hạn chế tối đa ảo tưởng thông tin.
"""


def main():
    print("=" * 60)
    print("SO SÁNH CÁC CHIẾN LƯỢC CHUNKING (EVALUATION)")
    print("=" * 60)
    print(f"Độ dài văn bản gốc: {len(SAMPLE_TEXT)} ký tự.\n")
    
    # 1. Fixed Character Chunking
    chunks_fixed = fixed_character_chunking(SAMPLE_TEXT, chunk_size=200, overlap=50)
    print(f"1. FIXED CHARACTER CHUNKING (Size=200, Overlap=50):")
    print(f"   - Số lượng chunk: {len(chunks_fixed)}")
    print(f"   - Độ dài trung bình: {sum(len(c) for c in chunks_fixed)/len(chunks_fixed):.1f} ký tự")
    print(f"   - Chunk đầu tiên: \"{chunks_fixed[0][:60]}...\"")
    print("-" * 50)

    # 2. Token Word Chunking
    chunks_tokens = token_based_chunking(SAMPLE_TEXT, chunk_size=40, overlap=10)
    print(f"2. TOKEN WORD-BASED CHUNKING (Size=40 từ, Overlap=10 từ):")
    print(f"   - Số lượng chunk: {len(chunks_tokens)}")
    print(f"   - Độ dài trung bình: {sum(len(c) for c in chunks_tokens)/len(chunks_tokens):.1f} ký tự")
    print(f"   - Chunk đầu tiên: \"{chunks_tokens[0][:60]}...\"")
    print("-" * 50)

    # 3. Recursive Character Chunking
    chunks_recursive = recursive_character_chunking(SAMPLE_TEXT, chunk_size=300, overlap=50)
    print(f"3. RECURSIVE CHARACTER CHUNKING (Size=300, Overlap=50):")
    print(f"   - Số lượng chunk: {len(chunks_recursive)}")
    print(f"   - Độ dài trung bình: {sum(len(c) for c in chunks_recursive)/len(chunks_recursive):.1f} ký tự")
    print(f"   - Chunk đầu tiên: \"{chunks_recursive[0][:60]}...\"")
    print("-" * 50)

    # 4. Semantic Chunking
    # We catch exceptions in case embedding client fails or is mock
    try:
        chunks_semantic = semantic_chunking(SAMPLE_TEXT, similarity_threshold=0.7)
        print(f"4. SEMANTIC CHUNKING (Threshold = 0.7):")
        print(f"   - Số lượng chunk: {len(chunks_semantic)}")
        print(f"   - Độ dài trung bình: {sum(len(c) for c in chunks_semantic)/len(chunks_semantic):.1f} ký tự")
        print(f"   - Chunk đầu tiên: \"{chunks_semantic[0][:60]}...\"")
    except Exception as e:
        print(f"4. SEMANTIC CHUNKING: Bị lỗi hoặc đang chạy offline/mock ({e})")
        
    print("=" * 60)
    print("Hoàn tất đánh giá chunking!")


if __name__ == "__main__":
    main()
