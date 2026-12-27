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
    expected_file = item.get("expected_filename")
    if expected_page is not None:
        page_ok = int(chunk.get("page", -1)) == int(expected_page)
        file_ok = (not expected_file) or (chunk.get("filename") == expected_file)
        return page_ok and file_ok

    text_lower = chunk.get("text", "").lower()
    keywords = [kw.lower() for kw in item.get("expected_keywords", [])]
    return any(kw in text_lower for kw in keywords)


def compute_metrics(ranks: list[int | None], latencies: list[float]) -> dict:
    n = len(ranks)
    if n == 0:
        return {"hit1": 0.0, "hit3": 0.0, "hit5": 0.0, "mrr": 0.0, "latency": 0.0}

    hit1 = sum(1 for r in ranks if r is not None and r <= 1) / n * 100
    hit3 = sum(1 for r in ranks if r is not None and r <= 3) / n * 100
    hit5 = sum(1 for r in ranks if r is not None and r <= 5) / n * 100
    mrr = sum((1.0 / r) for r in ranks if r is not None and r <= 5) / n
    avg_lat = sum(latencies) / n
    return {"hit1": hit1, "hit3": hit3, "hit5": hit5, "mrr": mrr, "latency": avg_lat}


def evaluate_mode(dataset: list[dict], mode: str, top_k: int = TOP_K) -> dict:
    all_ranks, all_lat = [], []
    by_cat = {"semantic": ([], []), "exact": ([], [])}

    for item in dataset:
        t0 = time.perf_counter()
        chunks = retrieve(item["question"], mode=mode, top_k=top_k)
        lat_ms = (time.perf_counter() - t0) * 1000

        rank = None
        for idx, c in enumerate(chunks, start=1):
            if is_relevant(c, item):
                rank = idx
                break

        all_ranks.append(rank)
        all_lat.append(lat_ms)

        cat = item.get("category")
        if cat in by_cat:
            by_cat[cat][0].append(rank)
            by_cat[cat][1].append(lat_ms)

    return {
        "mode": mode,
        "overall": compute_metrics(all_ranks, all_lat),
        "semantic": compute_metrics(*by_cat["semantic"]),
        "exact": compute_metrics(*by_cat["exact"]),
    }


def main():
    eval_file = Path(__file__).parent / "eval_questions.json"
    dataset = json.loads(eval_file.read_text(encoding="utf-8"))

    print(f"Đang đánh giá trên {len(dataset)} câu hỏi (chấm đúng trang, top_k={TOP_K})...\n")
    results = [evaluate_mode(dataset, mode) for mode in MODES]

    lines = [
        f"### 1. Kết quả tổng hợp ({len(dataset)} câu hỏi)",
        "",
        "| Chế độ tìm kiếm | Hit@1 (%) | Hit@3 (%) | Hit@5 (%) | MRR@5 | Độ trễ TB (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        o = r["overall"]
        lines.append(
            f"| `{r['mode']}` | {o['hit1']:.1f}% | {o['hit3']:.1f}% | {o['hit5']:.1f}% | {o['mrr']:.4f} | {o['latency']:.1f} |"
        )

    lines.extend([
        "",
        "### 2. Phân tích theo nhóm câu hỏi (MRR@5 & Hit@1)",
        "",
        "| Chế độ tìm kiếm | Diễn giải đồng nghĩa (`semantic`) | Thuật ngữ chính xác (`exact`) |",
        "| :--- | :---: | :---: |",
    ])
    for r in results:
        s = r["semantic"]
        e = r["exact"]
        lines.append(
            f"| `{r['mode']}` | MRR: {s['mrr']:.4f} (Hit@1: {s['hit1']:.1f}%) | MRR: {e['mrr']:.4f} (Hit@1: {e['hit1']:.1f}%) |"
        )

    report = "\n".join(lines)
    print(report)

    out_file = Path(__file__).parent / "eval_results.md"
    out_file.write_text(report + "\n", encoding="utf-8")
    print(f"\nĐã lưu bảng kết quả mới vào: {out_file}")


if __name__ == "__main__":
    main()
