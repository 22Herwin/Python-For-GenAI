"""Module 18.5 - Streamlit resource/data cache and progress patterns."""

import streamlit as st

@st.cache_data(ttl=3600)
def load_text(path: str) -> str:
    from pathlib import Path
    return Path(path).read_text(encoding="utf-8")

def process_with_progress(items: list, process) -> list:
    progress, output = st.progress(0, text="Processing..."), []
    for index, item in enumerate(items, 1):
        output.append(process(item))
        progress.progress(index / len(items), text=f"Processed {index}/{len(items)}")
    progress.empty()
    return output
