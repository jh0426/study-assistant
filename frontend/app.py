import os
import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Trợ lý Học tập AI",
    page_icon="🎓",
    layout="wide",
)

st.title("🎓 Trợ lý Học tập từ Tài liệu Môn học")
st.caption("RAG Hybrid Search (Vector + BM25) kèm trích dẫn trang & Agent sinh đề trắc nghiệm")


def check_backend_health() -> bool:
    try:
        res = requests.get(f"{BACKEND_URL}/health", timeout=3)
        return res.status_code == 200
    except Exception:
        return False


# ================= SIDEBAR =================
with st.sidebar:
    st.header("⚙️ Bảng điều khiển")

    if check_backend_health():
        st.success("Backend: Đang hoạt động")
    else:
        st.error("Backend: Chưa kết nối được (kiểm tra cổng 8000)")

    st.divider()
    st.subheader("📄 Nạp tài liệu PDF")
    uploaded_file = st.file_uploader("Chọn slide hoặc giáo trình (.pdf)", type=["pdf"])

    if st.button("Tải lên & Xử lý", type="primary", use_container_width=True, disabled=uploaded_file is None):
        with st.spinner("Đang đọc PDF, cắt đoạn và tạo vector..."):
            try:
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
                resp = requests.post(f"{BACKEND_URL}/documents/upload", files=files, timeout=120)
                if resp.status_code == 200:
                    data = resp.json()
                    st.success(
                        f"Đã nạp: **{data.get('filename', uploaded_file.name)}** "
                        f"({data.get('pages', '?')} trang, {data.get('chunks', '?')} đoạn)"
                    )
                else:
                    st.error(f"Lỗi {resp.status_code}: {resp.text}")
            except Exception as e:
                st.error(f"Không kết nối được Backend: {e}")

    st.divider()
    st.subheader("🔍 Cấu hình tìm kiếm")
    search_mode = st.selectbox(
        "Chế độ truy xuất",
        options=["hybrid", "vector", "bm25"],
        index=0,
        help="Hybrid kết hợp Vector + BM25 bằng thuật toán RRF",
    )
    top_k = st.slider("Số đoạn trích dẫn (top_k)", min_value=1, max_value=10, value=5)

    if st.button("🗑️ Xóa lịch sử chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ================= MAIN TABS =================
tab_chat, tab_quiz = st.tabs(["💬 Hỏi đáp tài liệu (RAG)", "📝 Ôn tập & Trắc nghiệm"])

# --- TAB 1: CHAT RAG ---
with tab_chat:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("citations"):
                with st.expander(f"📚 Xem {len(msg['citations'])} nguồn trích dẫn"):
                    for i, c in enumerate(msg["citations"], 1):
                        score = c.get("score")
                        score_txt = f" | Độ khớp: `{score:.4f}`" if isinstance(score, (int, float)) else ""
                        st.markdown(f"**{i}. {c.get('filename', 'Tài liệu')} — Trang {c.get('page', '?')}**{score_txt}")
                        st.caption(c.get("snippet", ""))

    if prompt := st.chat_input("Nhập câu hỏi về nội dung slide / giáo trình..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Đang truy xuất tài liệu và tổng hợp câu trả lời..."):
                try:
                    payload = {"question": prompt, "mode": search_mode, "top_k": top_k}
                    resp = requests.post(f"{BACKEND_URL}/chat", json=payload, timeout=120)
                    if resp.status_code == 200:
                        data = resp.json()
                        answer = data.get("answer", "Không nhận được câu trả lời.")
                        citations = data.get("citations", [])
                        st.markdown(answer)
                        if citations:
                            with st.expander(f"📚 Xem {len(citations)} nguồn trích dẫn"):
                                for i, c in enumerate(citations, 1):
                                    score = c.get("score")
                                    score_txt = f" | Độ khớp: `{score:.4f}`" if isinstance(score, (int, float)) else ""
                                    st.markdown(
                                        f"**{i}. {c.get('filename', 'Tài liệu')} — Trang {c.get('page', '?')}**{score_txt}"
                                    )
                                    st.caption(c.get("snippet", ""))
                        st.session_state.messages.append(
                            {"role": "assistant", "content": answer, "citations": citations}
                        )
                    else:
                        err = f"Lỗi từ Backend ({resp.status_code}): {resp.text}"
                        st.error(err)
                except Exception as e:
                    st.error(f"Lỗi kết nối: {e}")


# --- TAB 2: QUIZ AGENT ---
with tab_quiz:
    st.subheader("Sinh câu hỏi trắc nghiệm tự động từ tài liệu")

    col1, col2 = st.columns([3, 1])
    with col1:
        topic = st.text_input(
            "Chủ đề cần ôn tập",
            placeholder="Ví dụ: Overfitting và các chỉ số đánh giá mô hình",
        )
    with col2:
        num_questions = st.number_input("Số câu hỏi", min_value=1, max_value=10, value=5)

    if st.button("✨ Tạo đề trắc nghiệm", type="primary"):
        if not topic.strip():
            st.warning("Nhập chủ đề muốn ôn tập trước đã.")
        else:
            with st.spinner("AI đang đọc tài liệu và soạn đề..."):
                try:
                    resp = requests.post(
                        f"{BACKEND_URL}/quiz/generate",
                        json={"topic": topic.strip(), "num_questions": int(num_questions)},
                        timeout=120,
                    )
                    if resp.status_code == 200:
                        raw_data = resp.json()
                        questions = raw_data.get("questions", [])
                        if not questions:
                            st.warning("Không tạo được câu hỏi nào từ chủ đề này, thử từ khóa khác xem.")
                        else:
                            st.session_state.quiz_questions = questions
                            st.session_state.quiz_grade_result = None
                    else:
                        st.error(f"Lỗi {resp.status_code}: {resp.text}")
                except Exception as e:
                    st.error(f"Lỗi kết nối: {e}")

    if st.session_state.get("quiz_questions"):
        questions = st.session_state.quiz_questions
        st.divider()

        with st.form("quiz_form"):
            user_choices = {}
            for idx, q in enumerate(questions):
                q_text = q.get("question", f"Câu hỏi {idx + 1}")
                options = q.get("options", [])
                st.markdown(f"**Câu {idx + 1}: {q_text}**")
                if options:
                    user_choices[idx] = st.radio(
                        label=f"Chọn đáp án cho câu {idx + 1}",
                        options=list(range(len(options))),
                        format_func=lambda i, opts=options: opts[i],
                        key=f"quiz_q_{idx}",
                        label_visibility="collapsed",
                    )
                st.write("")

            submitted = st.form_submit_button("✅ Nộp bài & Chấm điểm", type="primary")

        if submitted:
            answers_list = [int(user_choices.get(i, 0)) for i in range(len(questions))]
            with st.spinner("Agent đang chấm bài và phân tích phần cần ôn tập..."):
                try:
                    resp = requests.post(
                        f"{BACKEND_URL}/quiz/grade",
                        json={"questions": questions, "user_answers": answers_list},
                        timeout=120,
                    )
                    if resp.status_code == 200:
                        st.session_state.quiz_grade_result = resp.json()
                    else:
                        st.error(f"Lỗi chấm bài ({resp.status_code}): {resp.text}")
                except Exception as e:
                    st.error(f"Lỗi kết nối khi chấm bài: {e}")

        if st.session_state.get("quiz_grade_result"):
            grade = st.session_state.quiz_grade_result
            results = grade.get("results", [])
            st.divider()

            for idx, res in enumerate(results):
                q = questions[idx] if idx < len(questions) else {}
                options = q.get("options", [])
                correct_idx = res.get("correct_index", 0)
                explanation = res.get("explanation", "Không có giải thích kèm theo.")
                source_file = res.get("source_file") or q.get("source_file") or "Tài liệu"
                page = res.get("page") or q.get("page")
                ref_txt = f" *(Nguồn: {source_file} - Trang {page})*" if page else f" *(Nguồn: {source_file})*"

                if res.get("is_correct"):
                    st.success(f"**Câu {idx + 1}: Chính xác!**\n\n💡 Giải thích: {explanation}{ref_txt}")
                else:
                    correct_label = options[correct_idx] if 0 <= correct_idx < len(options) else str(correct_idx)
                    st.error(
                        f"**Câu {idx + 1}: Chưa đúng.** Đáp án đúng là: **{correct_label}**\n\n"
                        f"💡 Giải thích: {explanation}{ref_txt}"
                    )

            score = grade.get("score", 0)
            total = grade.get("total", len(questions))
            pct = grade.get("percentage")
            if pct is None:
                pct = (score / total * 100) if total else 0.0
            elif total > 0 and score > 0 and pct <= 1.0:
                pct *= 100

            st.info(f"🎯 **Tổng kết: {score}/{total} câu đúng ({pct:.0f}%)**")

            recommendations = grade.get("study_recommendations", "").strip()
            if recommendations:
                st.subheader("📚 Gợi ý phần cần ôn tập từ Agent")
                with st.container(border=True):
                    st.markdown(recommendations)
