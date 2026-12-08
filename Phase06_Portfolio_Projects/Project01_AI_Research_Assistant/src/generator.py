import os
import anthropic

SYSTEM = "Answer only from supplied sources. Cite factual claims as [Source N]. If evidence is insufficient, say so."

def stream_answer(question: str, chunks: list, history: list[dict]):
    context = "\n\n---\n\n".join(f"[Source {i}] {c.source}, page {c.page}\n{c.text}" for i, c in enumerate(chunks, 1))
    messages = history + [{"role": "user", "content": f"Sources:\n{context}\n\nQuestion: {question}"}]
    with anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"]).messages.stream(model="claude-sonnet-4-5", max_tokens=1536, system=SYSTEM, messages=messages) as stream:
        yield from stream.text_stream
