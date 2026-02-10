import requests

def generate_response(prompt: str, model: str = "llama3.1", timeout: int = 300) -> str:
    r = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature" : 0.0
                }
            },
        timeout=timeout,
    )
    r.raise_for_status()
    return r.json()["response"]
