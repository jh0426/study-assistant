# 🎓 Trợ lý Học tập từ Tài liệu Môn học (RAG + Agent)

Ứng dụng hỏi đáp tài liệu môn học kèm trích dẫn trang chính xác và tự động sinh đề trắc nghiệm, chấm điểm, gợi ý lộ trình ôn tập dựa trên kiến trúc **Hybrid RAG (Vector + BM25 + RRF)** và **Google Gemini**.

## Kiến trúc & Công nghệ

- **Backend:** FastAPI, PyMuPDF, `rank-bm25`, `google-genai` (`gemini-embedding-001`, `gemini-3.5-flash-lite`) kèm cơ chế Exponential Backoff Retry khi API quá tải (429/503).
- **Vector Database:** Qdrant.
- **Frontend:** Streamlit (2 tab: Hỏi đáp RAG có trích nguồn & Ôn tập trắc nghiệm tự động).
- **Triển khai & Kiểm thử:** Docker, Docker Compose, Pytest, GitHub Actions CI.

## Chạy nhanh bằng Docker Compose

1. Tạo file `.env` tại thư mục gốc:
   ```env
   GEMINI_API_KEY=your_api_key_here
   QDRANT_URL=http://qdrant:6333
   DATA_DIR=/app/data
   ```
