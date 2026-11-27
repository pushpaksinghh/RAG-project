"""Answer generation with Claude, grounded in retrieved context."""
import os
from typing import List, Dict

import anthropic

SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the question using ONLY the provided "
    "context. If the answer is not in the context, say you don't know. "
    "Mention the source file names you used in square brackets, e.g. [sample.txt]."
)


class Generator:
    def __init__(self, model: str | None = None):
        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        self.model = model or os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")

    def answer(self, question: str, contexts: List[Dict]) -> str:
        context_block = "\n\n".join(
            f"[{c['source']}]\n{c['text']}" for c in contexts
        )
        message = self.client.messages.create(
            model=self.model,
            max_tokens=1000,
            system=SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": f"Context:\n{context_block}\n\nQuestion: {question}",
                }
            ],
        )
        return "".join(b.text for b in message.content if b.type == "text")
