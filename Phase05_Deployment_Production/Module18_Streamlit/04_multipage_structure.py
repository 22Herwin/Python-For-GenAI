"""Module 18.4 - Shared helpers for a multipage Streamlit application."""

def recommended_structure() -> list[str]:
    return ["app.py", "pages/", "components/", "utils/", ".streamlit/config.toml"]

if __name__ == "__main__":
    print("=== Recommended Multipage Streamlit Structure ===")
    for entry in recommended_structure():
        print(f"- {entry}")
    print("\nShared clients live in utils/; reusable UI lives in components/.")
