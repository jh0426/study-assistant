from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from google.genai import errors

from app.agent import format_context, generate_with_retry
from app.main import app

client = TestClient(app)


class FakeAPIError(errors.APIError):
    """Giả lập lỗi APIError (429/503) từ Gemini để kiểm thử cơ chế retry."""

    def __init__(self, code: int):
        self.code = code
        Exception.__init__(self, f"Simulated HTTP {code}")


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200


def test_format_context_includes_source_and_page():
    chunks = [
        {"filename": "chuong1.pdf", "page": 3, "text": "Overfitting xảy ra khi mô hình học vẹt."},
        {"filename": "chuong1.pdf", "page": 5, "text": "Dùng regularization để giảm overfitting."},
    ]
    result = format_context(chunks)
    assert "[Nguồn 1: chuong1.pdf - Trang 3]" in result
    assert "[Nguồn 2: chuong1.pdf - Trang 5]" in result
    assert "Overfitting xảy ra khi mô hình học vẹt." in result


@patch("app.agent.generate_with_retry")
@patch("app.agent.retrieve")
def test_chat_endpoint_returns_answer_and_citations(mock_retrieve, mock_generate):
    mock_retrieve.return_value = [
        {
            "filename": "hocmay.pdf",
            "page": 12,
            "text": "Regularization (L1, L2) giúp hạn chế overfitting bằng cách phạt trọng số lớn.",
            "score": 0.91234,
        }
    ]
    mock_generate.return_value = SimpleNamespace(
        text="Regularization giúp hạn chế overfitting [hocmay.pdf - Trang 12]."
    )

    response = client.post(
        "/chat",
        json={"question": "Làm sao giảm overfitting?", "mode": "hybrid", "top_k": 3},
    )

    assert response.status_code == 200
    data = response.json()
    assert "[hocmay.pdf - Trang 12]" in data["answer"]
    assert len(data["citations"]) == 1
    assert data["citations"][0]["filename"] == "hocmay.pdf"
    assert data["citations"][0]["page"] == 12


@patch("app.agent.retrieve")
def test_chat_endpoint_when_no_documents(mock_retrieve):
    mock_retrieve.return_value = []

    response = client.post(
        "/chat",
        json={"question": "Câu hỏi bất kỳ", "mode": "hybrid", "top_k": 3},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["citations"] == []
    assert "không tìm thấy" in data["answer"].lower() or "chưa có tài liệu" in data["answer"].lower()


@patch("app.agent.time.sleep", return_value=None)
@patch("app.agent.get_genai_client")
def test_generate_with_retry_recovers_after_503(mock_get_client, mock_sleep):
    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = [
        FakeAPIError(503),
        SimpleNamespace(text="Thành công sau khi thử lại"),
    ]
    mock_get_client.return_value = fake_client

    res = generate_with_retry(contents="Test prompt", max_retries=3)

    assert res.text == "Thành công sau khi thử lại"
    assert fake_client.models.generate_content.call_count == 2
    mock_sleep.assert_called_once_with(1)
