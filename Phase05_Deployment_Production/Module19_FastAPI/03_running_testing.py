"""Module 19.9 - Commands for development and tests."""

COMMANDS = ["uvicorn src.main:app --reload --port 8000", "pytest tests -v"]
if __name__ == "__main__": print("\n".join(COMMANDS))
