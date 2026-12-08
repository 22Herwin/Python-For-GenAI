import ast
import json
import math
import os
import subprocess
import sys
import tempfile
from datetime import datetime

def calculator(expression: str) -> str:
    """Evaluate arithmetic without exposing Python builtins."""
    tree = ast.parse(expression, mode="eval")
    allowed = (ast.Expression, ast.Constant, ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.USub, ast.UAdd)
    if any(not isinstance(node, allowed) for node in ast.walk(tree)): raise ValueError("Only arithmetic expressions are allowed")
    return str(eval(compile(tree, "<calculator>", "eval"), {"__builtins__": {}}, {}))

def python_repl(code: str) -> str:
    """Educational subprocess isolation; do not expose to untrusted public users."""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as handle: handle.write(code); path = handle.name
    try:
        result = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=15)
        return (result.stdout + result.stderr).strip()[:3000] or "(no output)"
    except subprocess.TimeoutExpired: return "Error: execution timed out"
    finally: os.unlink(path)

def web_search(query: str) -> str:
    """Search the web (mock results until a real provider is wired in)."""
    return json.dumps([{"title": f"Mock result for {query}", "url": "https://example.com", "snippet": "Replace this mock with Brave, Serper, or Tavily."}])

def get_datetime() -> str:
    """Return the current local date and time in ISO format."""
    return datetime.now().isoformat(timespec="seconds")
NOTES: dict[str, list[dict]] = {}
def save_note(title: str, content: str, session_id: str = "default") -> str:
    """Save a titled note for this session."""
    NOTES.setdefault(session_id, []).append({"title": title, "content": content}); return f"Saved '{title}'"
def get_notes(session_id: str) -> list[dict]: return NOTES.get(session_id, [])

TOOLS = {"calculator": calculator, "python_repl": python_repl, "web_search": web_search, "get_datetime": get_datetime, "save_note": save_note}
