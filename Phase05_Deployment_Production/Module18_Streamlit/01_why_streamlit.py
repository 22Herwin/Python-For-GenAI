"""Module 18.1 - Streamlit concepts used by GenAI applications."""

FEATURES = ["chat primitives", "session state", "token streaming", "file upload", "resource caching"]

if __name__ == "__main__":
    print("Streamlit reruns the script after each interaction.")
    print("Persist UI state with st.session_state.")
    print("Features:", ", ".join(FEATURES))
