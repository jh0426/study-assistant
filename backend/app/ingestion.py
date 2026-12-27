import json
import os
import uuid
import fitz  # PyMuPDF
from google import genai
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.config import COLLECTION_NAME, DATA_DIR, EMBED_MODEL, GEMINI_API_KEY, QDRANT_URL

os.makedirs(DATA_DIR, exist_ok=True)
CORPUS_PATH = os.path.join(DATA_DIR, "chunks.json")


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


def extract_pdf_chunks(file_path: str, filename: str) -> tuple[int, list[dict]]:
    doc = fitz.open(file_path)
    total_pages = len(doc)
    records = []

    for page_idx in range(total_pages):
        page_text = doc[page_idx].get_text("text")
        page_num = page_idx + 1  # Đánh số trang từ 1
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
    doc.close()
    return total_pages, records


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


def ingest_pdf(file_path: str, filename: str) -> dict:
    total_pages, records = extract_pdf_chunks(file_path, filename)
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
