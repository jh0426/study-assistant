from pydantic import BaseModel, Field


class Citation(BaseModel):
    filename: str
    page: int
    snippet: str
    score: float = 0.0


class ChatRequest(BaseModel):
    question: str
    mode: str = "hybrid"  # "hybrid", "vector", hoặc "bm25"
    top_k: int = 5


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation]


class QuizQuestion(BaseModel):
    id: int
    question: str
    options: list[str] = Field(description="Danh sách đúng 4 đáp án A, B, C, D")
    correct_index: int = Field(description="Chỉ số đáp án đúng từ 0 đến 3")
    explanation: str
    source_file: str
    page: int


class QuizGenerateRequest(BaseModel):
    topic: str
    num_questions: int = 5


class QuizResponse(BaseModel):
    topic: str
    questions: list[QuizQuestion]


class GradeRequest(BaseModel):
    questions: list[QuizQuestion]
    user_answers: list[int]  # Danh sách chỉ số 0-3 người dùng chọn


class QuestionResult(BaseModel):
    id: int
    is_correct: bool
    user_answer: int
    correct_index: int
    explanation: str
    source_file: str
    page: int


class GradeResponse(BaseModel):
    score: int
    total: int
    percentage: float
    results: list[QuestionResult]
    study_recommendations: str
