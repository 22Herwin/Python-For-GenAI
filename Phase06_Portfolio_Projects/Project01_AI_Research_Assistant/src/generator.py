import os
import anthropic
from src.config import chat_model, openai_client, use_amanai

SYSTEM = "Answer only from supplied sources. Cite factual claims as [Source N]. If evidence is insufficient, say so."

def stream_answer(question: str, chunks: list, history: list[dict]):
    context = "\n\n---\n\n".join(f"[Source {i}] {c.source}, page {c.page}\n{c.text}" for i, c in enumerate(chunks, 1))
    messages = history + [{"role": "user", "content": f"Sources:\n{context}\n\nQuestion: {question}"}]
    if use_amanai():
        stream = openai_client().chat.completions.create(model=chat_model(), max_tokens=1536, stream=True, messages=[{"role": "system", "content": SYSTEM}] + messages)
        for event in stream:
            if event.choices and event.choices[0].delta.content: yield event.choices[0].delta.content
        return
    with anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"]).messages.stream(model=chat_model(), max_tokens=1536, system=SYSTEM, messages=messages) as stream:
        yield from stream.text_stream
