import os
import shutil
from fastapi import FastAPI, File, HTTPException, UploadFile

from app.agent import answer_question, generate_quiz, grade_quiz
from app.config import DATA_DIR
from app.history import (
    clear_chat_history,
    delete_chat_turn,
    get_chat_history,
    init_history_db,
    save_chat_turn,
)
from app.ingestion import SUPPORTED_EXTENSIONS, ingest_document, load_corpus
from app.schemas import (
    ChatRequest,
    ChatResponse,
    GradeRequest,
    GradeResponse,
    QuizGenerateRequest,
    QuizResponse,
)

app = FastAPI(title="Study Assistant RAG + Agent API", version="1.1.0")
UPLOAD_DIR = os.path.join(DATA_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)
init_history_db()


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.get("/documents")
def list_documents():
    corpus = load_corpus()
    summary = {}
    for c in corpus:
        fname = c["filename"]
        summary[fname] = summary.get(fname, 0) + 1
    return {"documents": [{"filename": k, "chunks": v} for k, v in summary.items()]}


@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    safe_name = os.path.basename(file.filename or "")
    ext = os.path.splitext(safe_name)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Chỉ hỗ trợ file PDF (.pdf), PowerPoint (.pptx) hoặc Word (.docx).",
        )
    file_path = os.path.join(UPLOAD_DIR, safe_name)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    return ingest_document(file_path, safe_name)


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(req: ChatRequest):
    res = answer_question(req.question, mode=req.mode, top_k=req.top_k)
    try:
        answer_txt = res.answer if hasattr(res, "answer") else res.get("answer", "")
        raw_cits = res.citations if hasattr(res, "citations") else res.get("citations", [])
        cits_dicts = [
            c.model_dump() if hasattr(c, "model_dump") else dict(c)
            for c in raw_cits
        ]
        save_chat_turn(req.question, answer_txt, cits_dicts, mode=req.mode)
    except Exception:
        pass
    return res


@app.get("/history")
def get_history_endpoint():
    return {"history": get_chat_history()}


@app.delete("/history/{item_id}")
def delete_history_item_endpoint(item_id: int):
    deleted = delete_chat_turn(item_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Không tìm thấy lượt hỏi đáp này.")
    return {"deleted_id": item_id}


@app.delete("/history")
def clear_history_endpoint():
    count = clear_chat_history()
    return {"deleted_count": count}


@app.post("/quiz/generate", response_model=QuizResponse)
def quiz_generate_endpoint(req: QuizGenerateRequest):
    return generate_quiz(req.topic, num_questions=req.num_questions)


@app.post("/quiz/grade", response_model=GradeResponse)
def quiz_grade_endpoint(req: GradeRequest):
    return grade_quiz(req)
