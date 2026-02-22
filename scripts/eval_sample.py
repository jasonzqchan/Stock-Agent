import json

import requests


def run_eval(base_url: str = "http://localhost:8000") -> None:
    questions = [
        "Summarize recent trend for AAPL and mention any indicators you can compute.",
        "Compare MSFT and NVDA performance over the last month.",
        "What could explain TSLA movement recently? Use any local sources if available.",
    ]

    for question in questions:
        response = requests.post(f"{base_url}/ask", json={"query": question}, timeout=60)
        response.raise_for_status()
        data = response.json()
        print("Q:", question)
        print("A:", data.get("answer"))
        print("-" * 80)


if __name__ == "__main__":
    run_eval()
