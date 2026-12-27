import json
import sys
from collections import defaultdict
from pathlib import Path

from google.genai import types
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "backend"))

from app.agent import generate_with_retry  # noqa: E402


class EvalQuestion(BaseModel):
    question: str
    category: str  # "semantic" hoặc "exact"
    expected_filename: str
    expected_page: int
    expected_keywords: list[str]


class EvalDataset(BaseModel):
    items: list[EvalQuestion]


def load_pages(chunks_path: Path, max_pages: int = 20) -> list[dict]:
    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    grouped = defaultdict(list)
    for c in chunks:
        grouped[(c["filename"], int(c["page"]))].append(c["text"])

    pages = [
        {"filename": fn, "page": pg, "text": "\n".join(texts)[:1500]}
        for (fn, pg), texts in sorted(grouped.items())
    ]

    # Nếu tài liệu dài hơn max_pages thì lấy mẫu trải đều từ đầu đến cuối
    if len(pages) > max_pages:
        step = len(pages) / max_pages
        pages = [pages[int(i * step)] for i in range(max_pages)]
    return pages


def main():
    chunks_path = ROOT_DIR / "data" / "chunks.json"
    if not chunks_path.exists():
        print("Không tìm thấy data/chunks.json. Hãy upload ít nhất 1 file PDF qua Streamlit trước.")
        return

    pages = load_pages(chunks_path)
    print(f"Đã đọc {len(pages)} trang từ {chunks_path}. Đang sinh 12 câu hỏi đánh giá...")

    context = "\n\n".join(
        [f"[File: {p['filename']} | Trang: {p['page']}]\n{p['text']}" for p in pages]
    )

    prompt = f"""Bạn là chuyên gia đánh giá hệ thống tìm kiếm tài liệu (Information Retrieval).
Dựa trên nội dung các trang tài liệu dưới đây, hãy tạo đúng 12 câu hỏi đánh giá chia làm 2 nhóm rõ rệt:

1. Đúng 6 câu có `category` là "semantic" (Diễn giải đồng nghĩa - làm khó BM25):
   - Diễn đạt câu hỏi bằng ngôn ngữ đời thường, ví dụ thực tế hoặc từ đồng nghĩa.
   - TUYỆT ĐỐI KHÔNG lặp lại nguyên văn các từ khóa/thuật ngữ chuyên ngành quan trọng xuất hiện trên trang đáp án.
   - Ví dụ: thay vì hỏi "Overfitting là gì?", hãy hỏi "Tại sao mô hình học rất tốt trên tập bài tập lúc luyện nhưng gặp dữ liệu mới lại đoán sai liên tục?".

2. Đúng 6 câu có `category` là "exact" (Thuật ngữ / ký hiệu / công thức / tên riêng chính xác - làm khó Vector thuần):
   - Hỏi đích danh một thuật ngữ tiếng Anh, ký hiệu toán học, tên tham số, công thức hoặc cụm từ đặc thù chỉ xuất hiện ở trang đáp án đó.

Yêu cầu bắt buộc:
- `expected_filename` và `expected_page` PHẢI lấy chính xác từ tiêu đề `[File: ... | Trang: ...]` chứa câu trả lời.
- Trải đều câu hỏi sang nhiều trang khác nhau nhất có thể.
- Mỗi câu kèm 2-3 `expected_keywords` ngắn gọn có trong trang đáp án.

TÀI LIỆU:
{context}
"""

    res = generate_with_retry(
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=EvalDataset,
        ),
    )

    dataset = EvalDataset.model_validate_json(res.text)
    out_path = Path(__file__).parent / "eval_questions.json"
    out_path.write_text(
        json.dumps([item.model_dump() for item in dataset.items], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    sem_cnt = sum(1 for x in dataset.items if x.category == "semantic")
    ex_cnt = sum(1 for x in dataset.items if x.category == "exact")
    print(f"Đã tạo xong {len(dataset.items)} câu ({sem_cnt} semantic, {ex_cnt} exact) -> {out_path}")


if __name__ == "__main__":
    main()
