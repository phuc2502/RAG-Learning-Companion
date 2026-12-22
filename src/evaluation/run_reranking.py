import sys
import pandas as pd
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from src.config import settings
from src.rag import run_rag_pipeline
from src.evaluation.ragas_evaluator import run_full_evaluation

BENCHMARK_PATH = Path(__file__).resolve().parent / "benchmark_rag.csv"


def main():
    print("=" * 70)
    print("ĐÁNH GIÁ HIỆU SUẤT TRUY XUẤT: BASELINE VS FLASHRANK RERANKING")
    print("=" * 70)

    # 1. Load benchmark dataset
    if not BENCHMARK_PATH.exists():
        print(f"Lỗi: Không tìm thấy file benchmark tại {BENCHMARK_PATH}")
        return
        
    df = pd.read_csv(BENCHMARK_PATH)
    print(f"Đã nạp thành công {len(df)} câu hỏi đánh giá benchmark.\n")
    
    results = []

    # 2. Run evaluation loop
    for idx, row in df.iterrows():
        question = row["question"]
        ground_truth = row["ground_truth"]
        
        print(f"👉 Đang xử lý Câu {idx+1}/{len(df)}: \"{question[:50]}...\"")
        
        # --- A. BASELINE RAG (No Reranking) ---
        print("   -> Đang chạy chế độ Baseline RAG (Không Rerank)...")
        settings.ENABLE_RERANKING = False
        baseline_res = run_rag_pipeline(question, limit=3)
        baseline_context = "\n\n".join([s.text for s in baseline_res.sources])
        
        baseline_eval = run_full_evaluation(
            question=question,
            context=baseline_context,
            answer=baseline_res.answer,
            ground_truth=ground_truth
        )
        
        # --- B. RERANKED RAG (With FlashRank Reranking) ---
        print("   -> Đang chạy chế độ FlashRank Reranking...")
        settings.ENABLE_RERANKING = True
        reranked_res = run_rag_pipeline(question, limit=3)
        reranked_context = "\n\n".join([s.text for s in reranked_res.sources])
        
        reranked_eval = run_full_evaluation(
            question=question,
            context=reranked_context,
            answer=reranked_res.answer,
            ground_truth=ground_truth
        )
        
        results.append({
            "Question": question,
            "Baseline_Faithfulness": baseline_eval["faithfulness"]["score"],
            "Baseline_Relevance": baseline_eval["answer_relevance"]["score"],
            "Baseline_Precision": baseline_eval["context_precision"]["score"],
            "Baseline_Avg": baseline_eval["average_score"],
            
            "Reranked_Faithfulness": reranked_eval["faithfulness"]["score"],
            "Reranked_Relevance": reranked_eval["answer_relevance"]["score"],
            "Reranked_Precision": reranked_eval["context_precision"]["score"],
            "Reranked_Avg": reranked_eval["average_score"],
        })
        print("-" * 50)

    # 3. Create DataFrame and display comparison report
    results_df = pd.DataFrame(results)
    
    print("\n" + "=" * 80)
    print("BÁO CÁO KẾT QUẢ SO SÁNH ĐÁNH GIÁ CHẤT LƯỢNG RAG")
    print("=" * 80)
    
    # Calculate average scores
    avg_baseline_faith = results_df["Baseline_Faithfulness"].mean()
    avg_reranked_faith = results_df["Reranked_Faithfulness"].mean()
    
    avg_baseline_rel = results_df["Baseline_Relevance"].mean()
    avg_reranked_rel = results_df["Reranked_Relevance"].mean()
    
    avg_baseline_prec = results_df["Baseline_Precision"].mean()
    avg_reranked_prec = results_df["Reranked_Precision"].mean()
    
    avg_baseline_all = results_df["Baseline_Avg"].mean()
    avg_reranked_all = results_df["Reranked_Avg"].mean()

    comparison_data = {
        "Metric": ["Tính Trung Thực (Faithfulness)", "Độ Phù Hợp Câu Trả Lời (Relevance)", "Độ Chính Xác Ngữ Cảnh (Precision)", "ĐIỂM TRUNG BÌNH TỔNG THỂ"],
        "Baseline (Không Rerank)": [avg_baseline_faith, avg_baseline_rel, avg_baseline_prec, avg_baseline_all],
        "Reranked (FlashRank)": [avg_reranked_faith, avg_reranked_rel, avg_reranked_prec, avg_reranked_all]
    }
    
    report_df = pd.DataFrame(comparison_data)
    for col in ["Baseline (Không Rerank)", "Reranked (FlashRank)"]:
        report_df[col] = report_df[col].map(lambda x: f"{x:.3f}")
        
    print(report_df.to_string(index=False))
    print("=" * 80)
    
    improvement = (avg_reranked_all - avg_baseline_all) / (avg_baseline_all + 1e-9) * 100
    print(f"Hiệu suất trung bình tổng hợp thay đổi: {improvement:+.1f}% khi sử dụng FlashRank Reranker.")
    print("=" * 80)


if __name__ == "__main__":
    main()
