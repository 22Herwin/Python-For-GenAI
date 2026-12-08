"""Module 18.4 - Shared helpers for a multipage Streamlit application."""

def recommended_structure() -> list[str]:
    return ["app.py", "pages/", "components/", "utils/", ".streamlit/config.toml"]

if __name__ == "__main__":
    print("\n".join(recommended_structure()))
