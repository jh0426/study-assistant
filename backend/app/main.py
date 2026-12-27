import os
import shutil
from fastapi import FastAPI, File, HTTPException, UploadFile

from app.agent import answer_question, generate_quiz, grade_quiz
from app.config import DATA_DIR
from app.ingestion import ingest_pdf, load_corpus
from app.schemas import (
    ChatRequest,
    ChatResponse,
    GradeRequest,
    GradeResponse,
    QuizGenerateRequest,
    QuizResponse,
)

app = FastAPI(title="Study Assistant RAG + Agent API", version="1.0.0")
UPLOAD_DIR = os.path.join(DATA_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)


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
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Chỉ hỗ trợ file PDF (hãy xuất slide sang PDF trước).")
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    return ingest_pdf(file_path, file.filename)


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(req: ChatRequest):
    return answer_question(req.question, mode=req.mode, top_k=req.top_k)


@app.post("/quiz/generate", response_model=QuizResponse)
def quiz_generate_endpoint(req: QuizGenerateRequest):
    return generate_quiz(req.topic, num_questions=req.num_questions)


@app.post("/quiz/grade", response_model=GradeResponse)
def quiz_grade_endpoint(req: GradeRequest):
    return grade_quiz(req)
