import time
from google.genai import errors, types

from app.config import LLM_MODEL
from app.ingestion import get_genai_client
from app.retrieval import retrieve
from app.schemas import (
    ChatResponse,
    Citation,
    GradeRequest,
    GradeResponse,
    QuestionResult,
    QuizResponse,
)


def generate_with_retry(contents: str, config=None, max_retries: int = 4):
    """Gọi Gemini API kèm cơ chế tự thử lại khi gặp lỗi quá tải tạm thời (429/503)."""
    client = get_genai_client()
    for attempt in range(max_retries):
        try:
            if config is not None:
                return client.models.generate_content(
                    model=LLM_MODEL,
                    contents=contents,
                    config=config,
                )
            return client.models.generate_content(
                model=LLM_MODEL,
                contents=contents,
            )
        except errors.APIError as e:
            status_code = getattr(e, "code", None)
            if status_code in (429, 503) and attempt < max_retries - 1:
                wait_time = 2 ** attempt
                print(
                    f"[AGENT] Gemini API báo {status_code}, tự thử lại sau {wait_time}s "
                    f"(lần {attempt + 1}/{max_retries})..."
                )
                time.sleep(wait_time)
                continue
            raise


def format_context(chunks: list[dict]) -> str:
    blocks = []
    for i, c in enumerate(chunks, start=1):
        blocks.append(f"[Nguồn {i}: {c['filename']} - Trang {c['page']}]\n{c['text']}")
    return "\n\n".join(blocks)


def answer_question(question: str, mode: str = "hybrid", top_k: int = 5) -> ChatResponse:
    chunks = retrieve(question, mode=mode, top_k=top_k)
    if not chunks:
        return ChatResponse(
            answer="Chưa có tài liệu nào trong hệ thống hoặc không tìm thấy nội dung liên quan.",
            citations=[],
        )

    context = format_context(chunks)
    prompt = f"""Bạn là trợ lý học tập môn học.
Quy tắc bắt buộc:
1. Chỉ sử dụng thông tin trong NGỮ CẢNH dưới đây để trả lời.
2. Sau mỗi ý quan trọng, bắt buộc chèn trích dẫn chính xác theo dạng [Tên file - Trang X].
3. Nếu ngữ cảnh không chứa câu trả lời, nói rõ "Tài liệu hiện có không đề cập thông tin này".

NGỮ CẢNH:
{context}

CÂU HỎI: {question}
"""
    res = generate_with_retry(contents=prompt)

    citations = [
        Citation(
            filename=c["filename"],
            page=c["page"],
            snippet=c["text"][:220] + "...",
            score=round(c.get("score", 0.0), 4),
        )
        for c in chunks
    ]
    return ChatResponse(answer=res.text, citations=citations)


def generate_quiz(topic: str, num_questions: int = 5) -> QuizResponse:
    chunks = retrieve(topic, mode="hybrid", top_k=max(6, num_questions * 2))
    context = format_context(chunks)

    prompt = f"""Dựa DUY NHẤT vào ngữ cảnh tài liệu dưới đây, hãy tạo {num_questions} câu hỏi trắc nghiệm về chủ đề "{topic}".
Mỗi câu phải có đúng 4 lựa chọn (không cần ghi chữ A/B/C/D trước phương án), giải thích ngắn gọn, và ghi đúng tên file (`source_file`) cùng số trang (`page`) lấy thông tin.

NGỮ CẢNH:
{context}
"""
    res = generate_with_retry(
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=QuizResponse,
        ),
    )
    return QuizResponse.model_validate_json(res.text)


def grade_quiz(payload: GradeRequest) -> GradeResponse:
    results = []
    wrong_items = []
    correct_count = 0

    for q, user_ans in zip(payload.questions, payload.user_answers):
        is_correct = user_ans == q.correct_index
        if is_correct:
            correct_count += 1
        else:
            wrong_items.append(q)
        results.append(
            QuestionResult(
                id=q.id,
                is_correct=is_correct,
                user_answer=user_ans,
                correct_index=q.correct_index,
                explanation=q.explanation,
                source_file=q.source_file,
                page=q.page,
            )
        )

    total = len(payload.questions)
    pct = round((correct_count / total) * 100, 1) if total else 0.0

    if not wrong_items:
        recommendations = "Bạn trả lời đúng toàn bộ câu hỏi. Có thể chuyển sang chủ đề tiếp theo hoặc tăng độ khó đề thi."
    else:
        wrong_summary = "\n".join(
            [f"- Câu hỏi: {q.question} | Nguồn: {q.source_file} - Trang {q.page}" for q in wrong_items]
        )
        prompt = f"""Sinh viên vừa làm bài trắc nghiệm đạt {correct_count}/{total} ({pct}%).
Các câu làm sai:
{wrong_summary}

Hãy viết lộ trình ôn tập ngắn gọn, súc tích gồm:
1. Các lỗ hổng kiến thức chính cần bổ sung.
2. Danh sách cụ thể cần mở file nào, trang nào để đọc lại trước.
"""
        recommendations = generate_with_retry(contents=prompt).text

    return GradeResponse(
        score=correct_count,
        total=total,
        percentage=pct,
        results=results,
        study_recommendations=recommendations,
    )
