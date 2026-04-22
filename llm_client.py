import os
from groq import Groq
from config import cfg

_client = None

def get_llm():
    global _client
    if _client is None:
        _client = Groq(api_key=os.environ["GROQ_API_KEY"])
    return _client


def llm_call(prompt: str) -> str:
    client = get_llm()
    response = client.chat.completions.create(
        model=cfg["llm"]["model"],
        messages=[{"role": "user", "content": prompt}],
        temperature=cfg["llm"]["temperature"],
    )
    return response.choices[0].message.content.strip()
