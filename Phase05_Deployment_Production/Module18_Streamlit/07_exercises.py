"""Module 18 exercises - reusable analytics and export helpers."""

import json
from statistics import mean

def export_conversation(messages: list[dict]) -> str:
    return json.dumps(messages, ensure_ascii=False, indent=2)

def usage_metrics(query_count: int, tokens: list[int], retrieval_latencies_ms: list[float]) -> dict:
    return {"queries": query_count, "tokens": sum(tokens), "average_retrieval_ms": round(mean(retrieval_latencies_ms), 2) if retrieval_latencies_ms else 0.0}

if __name__ == "__main__":
    print(usage_metrics(2, [100, 140], [20.5, 31.2]))
