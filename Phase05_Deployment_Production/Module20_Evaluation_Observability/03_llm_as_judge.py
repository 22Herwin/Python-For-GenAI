"""Module 20.4 - LLM-as-judge dimensions with an injectable judge."""

from dataclasses import dataclass
from typing import Callable

@dataclass
class EvalScore:
    score: float
    reasoning: str
    passed: bool

def evaluate(dimension: str, payload: str, judge: Callable[[str, str], tuple[float, str]]) -> EvalScore:
    score, reasoning = judge(dimension, payload)
    score = max(0.0, min(1.0, float(score)))
    return EvalScore(score, reasoning, score >= 0.7)

def eval_faithfulness(answer: str, context: str, judge) -> EvalScore:
    return evaluate("faithfulness", f"Context:\n{context}\nAnswer:\n{answer}", judge)

def eval_answer_relevance(question: str, answer: str, judge) -> EvalScore:
    return evaluate("answer relevance", f"Question: {question}\nAnswer: {answer}", judge)

def eval_hallucination(answer: str, context: str, judge) -> EvalScore:
    return evaluate("absence of hallucination", f"Context:\n{context}\nAnswer:\n{answer}", judge)
