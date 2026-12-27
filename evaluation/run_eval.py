import json
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "backend"))

from app.retrieval import retrieve  # noqa: E402

MODES = ["vector", "bm25", "hybrid"]
TOP_K = 5


def is_relevant(chunk: dict, item: dict) -> bool:
    expected_page = item.get("expected_page")
    if expected_page is not None:
        return chunk.get("page") == expected_page

    text_lower = chunk.get("text", "").lower()
    keywords = [kw.lower() for kw in item.get("expected_keywords", [])]
    return any(kw in text_lower for kw in keywords)


def evaluate_mode(dataset: list[dict], mode: str, top_k: int = TOP_K) -> dict:
    hits = 0
    rr_total = 0.0
    latencies = []

    for item in dataset:
        t0 = time.perf_counter()
        chunks = retrieve(item["question"], mode=mode, top_k=top_k)
        latencies.append((time.perf_counter() - t0) * 1000)

        rank = None
        for idx, c in enumerate(chunks, start=1):
            if is_relevant(c, item):
                rank = idx
                break

        if rank is not None:
            hits += 1
            rr_total += 1.0 / rank

    n = len(dataset)
    return {
        "mode": mode,
        "hit_rate": (hits / n) * 100 if n else 0.0,
        "mrr": rr_total / n if n else 0.0,
        "avg_latency_ms": sum(latencies) / n if n else 0.0,
    }


def main():
    eval_file = Path(__file__).parent / "eval_questions.json"
    dataset = json.loads(eval_file.read_text(encoding="utf-8"))

    print(f"Đang đánh giá trên {len(dataset)} câu hỏi (top_k={TOP_K})...\n")
    results = [evaluate_mode(dataset, mode) for mode in MODES]

    lines = [
        f"| Chế độ tìm kiếm | Hit Rate@{TOP_K} (%) | MRR@{TOP_K} | Độ trễ trung bình (ms) |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for r in results:
        lines.append(
            f"| `{r['mode']}` | {r['hit_rate']:.1f}% | {r['mrr']:.4f} | {r['avg_latency_ms']:.1f} |"
        )

    table = "\n".join(lines)
    print(table)

    out_file = Path(__file__).parent / "eval_results.md"
    out_file.write_text(table + "\n", encoding="utf-8")
    print(f"\nĐã lưu bảng kết quả vào: {out_file}")


if __name__ == "__main__":
    main()
