import os
import sys
import shutil
import logging
import streamlit as st
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from src.config import settings
from src.store import vector_store
from src.indexing import index_pdf_file
from src.rag import run_rag_pipeline
from src.learning import generate_summary, generate_quiz, generate_flashcards, get_document_raw_text
from src.interfaces.styles import inject_premium_styles

# Configure page layout and style
st.set_page_config(
    page_title="RAG Learning Companion - AI Hỗ Trợ Tự Học Thông Minh",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Apply our custom premium CSS styling
inject_premium_styles()

logger = logging.getLogger("RAG.UI")


# Helper: Initialize Session State
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []
if "current_quiz" not in st.session_state:
    st.session_state.current_quiz = None
if "quiz_answers" not in st.session_state:
    st.session_state.quiz_answers = {}
if "quiz_submitted" not in st.session_state:
    st.session_state.quiz_submitted = False
if "current_flashcards" not in st.session_state:
    st.session_state.current_flashcards = None
if "flashcard_index" not in st.session_state:
    st.session_state.flashcard_index = 0
if "flashcard_flipped" not in st.session_state:
    st.session_state.flashcard_flipped = False


def update_indexed_files():
    """Fetches the updated list of indexed files from the vector store."""
    try:
        st.session_state.indexed_files = vector_store.list_indexed_files()
    except Exception as e:
        logger.error(f"Failed to fetch indexed files in UI: {e}")
        st.session_state.indexed_files = []


# Initial fetch
update_indexed_files()

# --- SIDEBAR: Ingestion & Document Manager ---
with st.sidebar:
    st.markdown('<div class="title-text" style="font-size: 1.8rem; margin-bottom: 20px;">🤖 RAG Companion</div>', unsafe_allow_html=True)
    st.markdown("Hệ thống trợ lý học tập AI dựa trên phương pháp tăng cường truy xuất dữ liệu.")
    st.markdown("---")
    
    # 1. File Upload section
    st.markdown("### 📂 Nạp Tài Liệu Mới")
    uploaded_file = st.file_uploader(
        "Tải lên tệp PDF của bạn", 
        type=["pdf"], 
        help="Hệ thống sẽ tự động tách nhỏ, trích xuất thông tin và lập chỉ mục vào Qdrant DB."
    )
    
    if uploaded_file is not None:
        save_path = settings.DATA_DIR / uploaded_file.name
        
        # Check if file has already been processed to avoid redundant heavy uploads
        if uploaded_file.name not in st.session_state.indexed_files:
            with st.spinner("🔄 Đang xử lý tài liệu PDF và tạo chỉ mục..."):
                try:
                    # Write locally
                    with open(save_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    
                    # Core index function call
                    chunks = index_pdf_file(save_path)
                    st.success(f"🎉 Nạp thành công: {uploaded_file.name} ({chunks} phân đoạn)!")
                    update_indexed_files()
                except Exception as e:
                    st.error(f"Lỗi nạp tài liệu: {e}")
        else:
            st.info(f"ℹ️ '{uploaded_file.name}' đã tồn tại trong cơ sở dữ liệu.")

    st.markdown("---")
    
    # 2. Document Manager Panel
    st.markdown("### 📚 Thư Viện Tài Liệu Đã Nạp")
    if st.session_state.indexed_files:
        for f in st.session_state.indexed_files:
            col1, col2 = st.columns([4, 1])
            col1.markdown(f"📄 **{f}**")
            # Delete handler
            if col2.button("🗑️", key=f"del_{f}"):
                with st.spinner("Đang xóa..."):
                    vector_store.delete_file_chunks(f)
                    # Clean up local raw file if exists
                    raw_file = settings.DATA_DIR / f
                    if raw_file.exists():
                        os.remove(raw_file)
                    st.success(f"Đã xóa {f}!")
                    update_indexed_files()
                    st.rerun()
    else:
        st.warning("📭 Thư viện hiện tại đang trống. Hãy tải lên tệp PDF đầu tiên của bạn!")
        
    st.markdown("---")
    st.markdown('<div style="text-align: center; color: #475569; font-size: 0.8rem;">Antigravity Design Studio © 2026</div>', unsafe_allow_html=True)


# --- MAIN INTERFACE: Navigation Tabs ---
st.markdown('<div class="title-text" style="font-size: 2.8rem; text-align: center; margin-top: 15px; margin-bottom: 5px;">RAG Learning Companion</div>', unsafe_allow_html=True)
st.markdown('<div style="text-align: center; color: #94a3b8; font-size: 1.1rem; margin-bottom: 30px;">Học tập chủ động, ôn tập hiệu quả với trợ lý tri thức chuyên sâu</div>', unsafe_allow_html=True)

tab_qa, tab_learn, tab_eval = st.tabs([
    "🔍 Hỏi Đáp Thông Minh (RAG QA)", 
    "🎓 Góc Ôn Tập & Tự Học (Learning Hub)", 
    "📊 Đánh Giá & Kiểm Định (Evaluation)"
])


# ==========================================
# TAB 1: RAG QUESTION & ANSWERING
# ==========================================
with tab_qa:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("### 🔍 Đặt câu hỏi truy vấn tài liệu")
    st.markdown("Nhận ngay câu trả lời chính xác, cô đọng được trích xuất trực tiếp kèm nguồn tham chiếu trang cụ thể từ kho tài liệu của bạn.")
    
    # QA Settings Controls
    col_file, col_limit, col_rerank = st.columns([3, 1, 1])
    
    selected_file = col_file.selectbox(
        "Lọc phạm vi tìm kiếm theo tài liệu:",
        ["Tất cả tài liệu"] + st.session_state.indexed_files
    )
    
    limit_val = col_limit.number_input("Số lượng nguồn tối đa:", min_value=1, max_value=10, value=3)
    
    rerank_toggle = col_rerank.toggle("Kích hoạt Reranking", value=settings.ENABLE_RERANKING, help="Sử dụng FlashRank để sắp xếp lại các đoạn ngữ nghĩa nhằm tối ưu độ chính xác.")
    settings.ENABLE_RERANKING = rerank_toggle
    
    # Search Query Box
    query_text = st.text_input("Nhập câu hỏi học tập của bạn tại đây:", placeholder="Ví dụ: RAG viết tắt của từ gì? Qdrant có nhiệm vụ gì?")
    
    if st.button("Hỏi Trợ Lý AI", key="ask_button"):
        if not query_text.strip():
            st.warning("Vui lòng nhập câu hỏi.")
        else:
            filter_file = None if selected_file == "Tất cả tài liệu" else selected_file
            
            with st.spinner("🧠 Trí tuệ AI đang đọc và phân tích tài liệu để trả lời..."):
                try:
                    response = run_rag_pipeline(
                        query=query_text,
                        file_name=filter_file,
                        limit=limit_val
                    )
                    
                    # Display Answer block
                    st.markdown("#### 🤖 Trợ lý AI Phản Hồi:")
                    st.markdown(f'<div class="answer-box">{response.answer}</div>', unsafe_allow_html=True)
                    
                    # Display expanded query info if different
                    if response.expanded_query and response.expanded_query != query_text:
                        st.markdown(f'<p style="color: #64748b; font-size: 0.8rem; margin-top: 5px;">🚀 <i>Câu hỏi được tối ưu hóa tìm kiếm: "{response.expanded_query}"</i></p>', unsafe_allow_html=True)
                    
                    # Display Source nodes
                    if response.sources:
                        st.markdown("#### 📚 Nguồn trích dẫn:")
                        cols_source = st.columns(len(response.sources))
                        for i, src in enumerate(response.sources):
                            with cols_source[i]:
                                st.markdown(f"""
                                <div style="background: rgba(30, 41, 59, 0.3); border: 1px solid rgba(255,255,255,0.05); border-radius: 8px; padding: 12px; height: 100%;">
                                    <span class="source-badge">Nguồn {i+1}</span>
                                    <p style="font-size: 0.85rem; font-weight: 600; margin-bottom: 4px; color:#60a5fa;">📄 {src.source_file}</p>
                                    <p style="font-size: 0.75rem; color:#94a3b8;">Trang: {src.page_number} | Score: {src.score:.3f}</p>
                                    <p style="font-size: 0.8rem; line-height: 1.4; color:#cbd5e1; border-top: 1px solid rgba(255,255,255,0.05); padding-top: 6px; font-style: italic;">
                                        "{src.text[:180].strip()}..."
                                    </p>
                                </div>
                                """, unsafe_allow_html=True)
                    else:
                        st.info("Không có nguồn trích dẫn cụ thể nào được truy xuất.")
                except Exception as e:
                    st.error(f"Đã xảy ra lỗi khi tạo phản hồi: {e}")
                    
    st.markdown('</div>', unsafe_allow_html=True)


# ==========================================
# TAB 2: LEARNING HUB (SUMMARY, QUIZ, FLASHCARDS)
# ==========================================
with tab_learn:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("### 🎓 Trung Tâm Ôn Luyện Kiến Thức Của Bạn")
    st.markdown("Chọn một tài liệu trong thư viện của bạn để kích hoạt hệ thống tự động sinh tài liệu hỗ trợ học tập đắc lực.")
    
    if not st.session_state.indexed_files:
        st.warning("⚠️ Chưa có tài liệu nào trong thư viện. Vui lòng nạp tài liệu ở thanh bên trái trước khi bắt đầu ôn tập.")
    else:
        learn_file = st.selectbox(
            "Chọn tài liệu cần ôn luyện:",
            st.session_state.indexed_files,
            key="learn_file_select"
        )
        
        # Sub-tabs for specific educational features
        sub_summary, sub_quiz, sub_flashcard = st.tabs([
            "📝 Tóm Tắt Tài Liệu (Summary)", 
            "✏️ Đề Trắc Nghiệm Tự Học (Quiz)", 
            "🗂️ Thẻ Nhớ Học Chủ Động (Flashcards)"
        ])
        
        # --- SUB-TAB A: SUMMARY ---
        with sub_summary:
            st.markdown("#### 📝 Biên soạn Báo Cáo Tóm Tắt Tổng Quan")
            st.markdown("Mô hình AI sẽ phân tích cấu trúc, trích xuất các luận điểm và thuật ngữ cốt lõi để biên soạn một bản tóm tắt học thuật hoàn chỉnh.")
            
            detailed_toggle = st.toggle("Tóm tắt chi tiết chuyên sâu", value=True)
            
            if st.button("Tạo Bản Tóm Tắt Ngay", key="btn_summary"):
                with st.spinner("📝 Đang phân tích và tổng hợp báo cáo..."):
                    try:
                        summary_result = generate_summary(learn_file, detailed=detailed_toggle)
                        st.markdown("---")
                        st.markdown(summary_result)
                        
                        # Export path
                        out_dir = settings.DATA_DIR / f"summary_{Path(learn_file).stem}.md"
                        with open(out_dir, "w", encoding="utf-8") as f:
                            f.write(summary_result)
                            
                        st.success(f"💾 Báo cáo tóm tắt đã được lưu cục bộ tại {out_dir}")
                    except Exception as e:
                        st.error(f"Lỗi tạo tóm tắt: {e}")
                        
        # --- SUB-TAB B: MCQ QUIZ ---
        with sub_quiz:
            st.markdown("#### ✏️ Kiểm tra trắc nghiệm củng cố kiến thức")
            st.markdown("AI tự thiết kế bộ câu hỏi trắc nghiệm MCQ dựa trên nội dung độc quyền của tài liệu giúp bạn kiểm tra lỗ hổng kiến thức tức thì.")
            
            num_q = st.slider("Số lượng câu hỏi cần soạn:", min_value=3, max_value=10, value=5)
            
            if st.button("Soạn Đề Thi Trắc Nghiệm Mới", key="btn_quiz"):
                with st.spinner("✍️ AI đang phân tích dữ liệu chuyên ngành và soạn đề thi..."):
                    try:
                        raw_text = get_document_raw_text(learn_file)
                        if not raw_text:
                            st.error("Tài liệu trống hoặc chưa index.")
                        else:
                            # Save to session
                            st.session_state.current_quiz = generate_quiz(raw_text, num_questions=num_q)
                            st.session_state.quiz_answers = {}
                            st.session_state.quiz_submitted = False
                            st.success("🎉 Đề thi trắc nghiệm đã soạn sẵn sàng! Hãy trả lời bên dưới.")
                    except Exception as e:
                        st.error(f"Lỗi soạn đề thi: {e}")
                        
            # Render interactive quiz
            if st.session_state.current_quiz and st.session_state.current_quiz.questions:
                st.markdown("---")
                quiz = st.session_state.current_quiz
                
                # Render question cards
                for i, q in enumerate(quiz.questions):
                    st.markdown(f"##### **Câu {i+1}:** {q.question}")
                    
                    # Formulate choices
                    options_list = [f"{k}. {v}" for k, v in q.options.items()]
                    
                    # Pick previous selected index if exists
                    prev_selection = st.session_state.quiz_answers.get(i, None)
                    prev_idx = options_list.index(prev_selection) if prev_selection in options_list else 0
                    
                    # Render single choice radio button
                    selected = st.radio(
                        f"Lựa chọn cho Câu {i+1}:",
                        options_list,
                        index=prev_idx,
                        key=f"q_radio_{i}",
                        disabled=st.session_state.quiz_submitted,
                        label_visibility="collapsed"
                    )
                    
                    # Save choice
                    st.session_state.quiz_answers[i] = selected
                    st.markdown("")
                
                # Submission trigger
                if not st.session_state.quiz_submitted:
                    if st.button("Nộp Bài & Chấm Điểm", key="submit_quiz"):
                        st.session_state.quiz_submitted = True
                        st.rerun()
                else:
                    # CALCULATE SCORE & VISUALIZE FEEDBACK
                    st.markdown("### 📊 KẾT QUẢ BÀI LÀM CỦA BẠN")
                    
                    score = 0
                    for i, q in enumerate(quiz.questions):
                        user_ans = st.session_state.quiz_answers.get(i, "").split(".")[0].strip()
                        correct_ans = q.correct_answer.strip()
                        if user_ans == correct_ans:
                            score += 1
                            
                    percentage = (score / len(quiz.questions)) * 100
                    
                    # Visual Metric
                    col_met1, col_met2 = st.columns(2)
                    col_met1.metric("Đúng", f"{score}/{len(quiz.questions)} Câu")
                    col_met2.metric("Tỉ lệ chính xác", f"{percentage:.1f}%")
                    
                    # Detailed feedback panel
                    for i, q in enumerate(quiz.questions):
                        user_choice = st.session_state.quiz_answers.get(i, "")
                        user_ans = user_choice.split(".")[0].strip()
                        correct_ans = q.correct_answer.strip()
                        
                        st.markdown(f"##### **Câu {i+1}:** {q.question}")
                        
                        if user_ans == correct_ans:
                            st.markdown(f'🟢 **Lựa chọn của bạn:** {user_choice} — *Đúng chính xác!*')
                        else:
                            st.markdown(f'🔴 **Lựa chọn của bạn:** {user_choice} — *Chưa chính xác.*')
                            st.markdown(f'🟢 **Đáp án đúng:** {correct_ans}. {q.options.get(correct_ans)}')
                            
                        # Show Explanation disclosure
                        with st.expander(f"🔑 Xem giải thích chi tiết cho Câu {i+1}"):
                            st.markdown(q.explanation)
                        st.markdown("---")
                        
                    # Reset option
                    if st.button("Làm Đề Khác / Làm Lại", key="reset_quiz"):
                        st.session_state.current_quiz = None
                        st.session_state.quiz_answers = {}
                        st.session_state.quiz_submitted = False
                        st.rerun()
            
        # --- SUB-TAB C: FLASHCARDS ---
        with sub_flashcard:
            st.markdown("#### 🗂️ Phương pháp Active Recall thông qua Flashcards")
            st.markdown("Kích hoạt trí nhớ chủ động bằng việc trả lời nhanh các mệnh đề mặt trước rồi lật mặt sau so khớp câu trả lời cô đọng.")
            
            num_fc = st.slider("Số lượng thẻ nhớ cần soạn:", min_value=3, max_value=12, value=5)
            
            if st.button("Biên Soạn Bộ Flashcards Mới", key="btn_flashcard"):
                with st.spinner("🗂️ AI đang biên soạn các thẻ ôn tập thông minh..."):
                    try:
                        raw_text = get_document_raw_text(learn_file)
                        if not raw_text:
                            st.error("Tài liệu trống hoặc chưa index.")
                        else:
                            # Save to session
                            st.session_state.current_flashcards = generate_flashcards(raw_text, num_flashcards=num_fc)
                            st.session_state.flashcard_index = 0
                            st.session_state.flashcard_flipped = False
                            st.success("🎉 Bộ thẻ nhớ đã chuẩn bị xong! Hãy ôn tập bên dưới.")
                    except Exception as e:
                        st.error(f"Lỗi soạn Flashcards: {e}")
                        
            # Render interactive Flashcards deck
            if st.session_state.current_flashcards and st.session_state.current_flashcards.flashcards:
                st.markdown("---")
                fc_set = st.session_state.current_flashcards
                idx = st.session_state.flashcard_index
                card = fc_set.flashcards[idx]
                
                # Active deck progress
                st.markdown(f"<p style='text-align: center; color: #94a3b8; font-weight:600;'>Thẻ số {idx+1} / {len(fc_set.flashcards)}</p>", unsafe_allow_html=True)
                
                # Premium Flippable Card UI
                is_flipped = st.session_state.flashcard_flipped
                
                card_side = "Mặt sau (Back) - Đáp án" if is_flipped else "Mặt trước (Front) - Thuật ngữ / Câu hỏi"
                card_side_color = "#38bdf8" if is_flipped else "#f43f5e"
                card_content = card.back if is_flipped else card.front
                
                st.markdown(f"""
                <div class="flashcard-wrapper">
                    <span class="flashcard-side-label" style="color: {card_side_color};">{card_side}</span>
                    <div class="flashcard-content">{card_content}</div>
                </div>
                """, unsafe_allow_html=True)
                
                st.markdown("")
                
                # Flashcard Navigation buttons
                col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
                
                # Previous button
                if col_btn1.button("⬅️ Thẻ trước", disabled=(idx == 0)):
                    st.session_state.flashcard_index -= 1
                    st.session_state.flashcard_flipped = False
                    st.rerun()
                    
                # Flip button
                if col_btn2.button("🔄 Lật mặt thẻ", use_container_width=True):
                    st.session_state.flashcard_flipped = not st.session_state.flashcard_flipped
                    st.rerun()
                    
                # Next button
                if col_btn3.button("Thẻ tiếp ➡️", disabled=(idx == len(fc_set.flashcards) - 1)):
                    st.session_state.flashcard_index += 1
                    st.session_state.flashcard_flipped = False
                    st.rerun()
                    
                # Export deck option
                if st.button("Xuất Bộ Thẻ Nhớ Ra File Markdown (.md)", key="export_fc"):
                    try:
                        out_fc = settings.DATA_DIR / f"flashcards_{Path(learn_file).stem}.md"
                        with open(out_fc, "w", encoding="utf-8") as f:
                            f.write(f"# Bộ Flashcard Ôn Tập: {learn_file}\n\n")
                            for k, fc in enumerate(fc_set.flashcards):
                                f.write(f"### Thẻ {k+1}\n- **Mặt Trước**: {fc.front}\n- **Mặt Sau**: {fc.back}\n\n")
                        st.success(f"💾 Đã lưu file flashcards thành công tại: {out_fc}")
                    except Exception as e:
                        st.error(f"Lỗi xuất file: {e}")
                        
    st.markdown('</div>', unsafe_allow_html=True)


# ==========================================
# TAB 3: EVALUATION & STATS
# ==========================================
with tab_eval:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("### 📊 Bảng Điều Khiển Kiểm Định & Đánh Giá Chất Lượng RAG")
    st.markdown("Thực hiện các phân tích thực nghiệm để so khớp các chiến lược tối ưu hóa và chất lượng câu trả lời.")
    
    # 1. Quick Stats Grid
    st.markdown("#### ⚡ Thống Kê Tổng Thể Kho Tri Thức")
    total_docs = len(st.session_state.indexed_files)
    
    st.markdown(f"""
    <div class="stat-container">
        <div class="stat-box">
            <div class="stat-val">{total_docs}</div>
            <div class="stat-label">Tài liệu đã index</div>
        </div>
        <div class="stat-box">
            <div class="stat-val">{"Qdrant Local" if settings.QDRANT_MODE == "local" else "Server"}</div>
            <div class="stat-label">Trạng thái Vector DB</div>
        </div>
        <div class="stat-box">
            <div class="stat-val">{"Gemini" if settings.LLM_PROVIDER == "gemini" else "OpenAI"}</div>
            <div class="stat-label">Mô hình AI cốt lõi</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("#### 🧪 Trình Đánh Giá Các Phương Pháp (Evaluation Runners)")
    
    col_run1, col_run2 = st.columns(2)
    
    # Chunking comparison run
    with col_run1:
        st.markdown("##### 🔍 So Sánh Các Chiến Lược Phân Đoạn (Chunking)")
        st.markdown("Chạy thuật toán so sánh số lượng chunk, độ dài trung bình ký tự giữa các phương pháp Fixed, Token, Recursive, và Semantic Chunking.")
        
        if st.button("Chạy Đánh Giá Chunking", key="btn_run_chunk"):
            with st.spinner("Đang chạy phân tích thuật toán..."):
                # We can execute run_chunking via subprocess or call its main logic
                try:
                    import io
                    from contextlib import redirect_stdout
                    from src.evaluation.run_chunking import main as chunking_main
                    
                    f = io.StringIO()
                    with redirect_stdout(f):
                        chunking_main()
                    out = f.getvalue()
                    
                    st.code(out, language="text")
                except Exception as e:
                    st.error(f"Lỗi chạy đánh giá chunking: {e}")
                    
    # Reranking comparison run
    with col_run2:
        st.markdown("##### ⚡ Đánh Giá Chất Lượng: Reranking vs Baseline")
        st.markdown("Chạy bộ kiểm định benchmark (`benchmark_rag.csv`) sử dụng LLM làm giám khảo (LLM-as-a-judge) để đánh giá độ chính xác thực tế.")
        
        if st.button("Chạy Đánh Giá Reranking Benchmarks", key="btn_run_rerank"):
            with st.spinner("Đang chạy kiểm định Ragas Judge (quá trình này có thể mất ít phút do gọi LLM chấm điểm)..."):
                try:
                    import io
                    from contextlib import redirect_stdout
                    from src.evaluation.run_reranking import main as rerank_main
                    
                    f = io.StringIO()
                    with redirect_stdout(f):
                        rerank_main()
                    out = f.getvalue()
                    
                    st.code(out, language="text")
                except Exception as e:
                    st.error(f"Lỗi chạy kiểm định Reranking: {e}. Vui lòng kiểm tra chắc chắn đã cấu hình API Key trong file `.env`.")
                    
    st.markdown('</div>', unsafe_allow_html=True)
