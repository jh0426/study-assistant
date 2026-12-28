import json
import os
import uuid
import fitz  # PyMuPDF
from docx import Document as DocxDocument
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph
from google import genai
from pptx import Presentation
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.config import COLLECTION_NAME, DATA_DIR, EMBED_MODEL, GEMINI_API_KEY, QDRANT_URL

os.makedirs(DATA_DIR, exist_ok=True)
CORPUS_PATH = os.path.join(DATA_DIR, "chunks.json")
SUPPORTED_EXTENSIONS = {".pdf", ".pptx", ".docx"}


def get_genai_client() -> genai.Client:
    return genai.Client(api_key=GEMINI_API_KEY)


def get_qdrant_client() -> QdrantClient:
    return QdrantClient(url=QDRANT_URL)


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    chunks = []
    start = 0
    while start < len(cleaned):
        end = start + chunk_size
        chunks.append(cleaned[start:end])
        if end >= len(cleaned):
            break
        start = end - overlap
    return chunks


def _build_page_records(filename: str, page_texts: list[str]) -> tuple[int, list[dict]]:
    records = []
    for idx, page_text in enumerate(page_texts):
        page_num = idx + 1  # Đánh số trang / slide từ 1
        for c_idx, text in enumerate(chunk_text(page_text)):
            raw_id = f"{filename}_p{page_num}_c{c_idx}"
            records.append(
                {
                    "id": str(uuid.uuid5(uuid.NAMESPACE_DNS, raw_id)),
                    "filename": filename,
                    "page": page_num,
                    "text": text,
                }
            )
    return len(page_texts), records


def extract_pdf_chunks(file_path: str, filename: str) -> tuple[int, list[dict]]:
    doc = fitz.open(file_path)
    page_texts = [doc[page_idx].get_text("text") for page_idx in range(len(doc))]
    doc.close()
    return _build_page_records(filename, page_texts)


def extract_pptx_chunks(file_path: str, filename: str) -> tuple[int, list[dict]]:
    prs = Presentation(file_path)
    slide_texts = []

    for slide in prs.slides:
        parts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                txt = shape.text_frame.text.strip()
                if txt:
                    parts.append(txt)
            if shape.has_table:
                for row in shape.table.rows:
                    row_txt = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                    if row_txt:
                        parts.append(row_txt)
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                parts.append(f"[Ghi chú slide] {notes}")
        slide_texts.append("\n".join(parts))

    return _build_page_records(filename, slide_texts)


def _has_docx_page_break(element) -> bool:
    for br in element.iter(qn("w:br")):
        if br.get(qn("w:type")) == "page":
            return True
    for _ in element.iter(qn("w:lastRenderedPageBreak")):
        return True
    return False


def extract_docx_chunks(file_path: str, filename: str, chars_per_page: int = 1800) -> tuple[int, list[dict]]:
    doc = DocxDocument(file_path)
    pages: list[str] = []
    current_parts: list[str] = []
    current_len = 0

    def flush_page() -> None:
        nonlocal current_parts, current_len
        if current_parts:
            pages.append("\n".join(current_parts))
            current_parts = []
            current_len = 0

    for child in doc.element.body.iterchildren():
        if child.tag == qn("w:p"):
            para = Paragraph(child, doc)
            txt = para.text.strip()
            if txt:
                if current_len + len(txt) > chars_per_page and current_parts:
                    flush_page()
                current_parts.append(txt)
                current_len += len(txt)
            if _has_docx_page_break(child):
                flush_page()
        elif child.tag == qn("w:tbl"):
            table = Table(child, doc)
            rows_txt = []
            for row in table.rows:
                row_str = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_str:
                    rows_txt.append(row_str)
            tbl_txt = "\n".join(rows_txt)
            if tbl_txt:
                if current_len + len(tbl_txt) > chars_per_page and current_parts:
                    flush_page()
                current_parts.append(tbl_txt)
                current_len += len(tbl_txt)

    flush_page()
    return _build_page_records(filename, pages)


def extract_document_chunks(file_path: str, filename: str) -> tuple[int, list[dict]]:
    ext = os.path.splitext(filename or file_path)[1].lower()
    if ext == ".pdf":
        return extract_pdf_chunks(file_path, filename)
    if ext == ".pptx":
        return extract_pptx_chunks(file_path, filename)
    if ext == ".docx":
        return extract_docx_chunks(file_path, filename)
    raise ValueError(f"Định dạng không hỗ trợ: {ext}. Chỉ chấp nhận PDF, PPTX, DOCX.")


def embed_texts(texts: list[str], batch_size: int = 50) -> list[list[float]]:
    client = get_genai_client()
    all_vectors = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        res = client.models.embed_content(model=EMBED_MODEL, contents=batch)
        all_vectors.extend([emb.values for emb in res.embeddings])
    return all_vectors


def load_corpus() -> list[dict]:
    if not os.path.exists(CORPUS_PATH):
        return []
    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def save_corpus(records: list[dict]) -> None:
    existing = {item["id"]: item for item in load_corpus()}
    for r in records:
        existing[r["id"]] = r
    with open(CORPUS_PATH, "w", encoding="utf-8") as f:
        json.dump(list(existing.values()), f, ensure_ascii=False, indent=2)


def ingest_document(file_path: str, filename: str) -> dict:
    total_pages, records = extract_document_chunks(file_path, filename)
    if not records:
        return {"filename": filename, "pages": total_pages, "chunks": 0}

    vectors = embed_texts([r["text"] for r in records])
    qdrant = get_qdrant_client()

    # Tạo collection nếu chưa có
    existing_cols = [c.name for c in qdrant.get_collections().collections]
    if COLLECTION_NAME not in existing_cols:
        qdrant.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE),
        )

    points = [
        PointStruct(id=r["id"], vector=vec, payload=r)
        for r, vec in zip(records, vectors)
    ]
    qdrant.upsert(collection_name=COLLECTION_NAME, points=points)
    save_corpus(records)

    return {"filename": filename, "pages": total_pages, "chunks": len(records)}


def ingest_pdf(file_path: str, filename: str) -> dict:
    """Giữ tương thích ngược với code và unit test cũ."""
    return ingest_document(file_path, filename)
