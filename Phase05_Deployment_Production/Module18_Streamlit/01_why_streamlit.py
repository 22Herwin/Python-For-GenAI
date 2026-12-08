"""Module 18.1 - Streamlit concepts used by GenAI applications."""

FEATURES = ["chat primitives", "session state", "token streaming", "file upload", "resource caching"]

if __name__ == "__main__":
    print("=== Why Streamlit for GenAI Applications ===")
    print("Streamlit reruns the script after each interaction.")
    print("Persist UI state with st.session_state.")
    print("\nCore features:")
    for number, feature in enumerate(FEATURES, 1):
        print(f"{number}. {feature}")
