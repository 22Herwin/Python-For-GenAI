from src.models.requests import ChatRequest

def test_valid_request():
    request = ChatRequest(messages=[{"role": "user", "content": "hello"}])
    assert request.max_tokens == 1024
    assert request.model == "amanai/claude-sonnet-5.5"
