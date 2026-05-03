from typing import Dict, List
from openai import OpenAI


SYSTEM_PROMPT = """You are a NASA Mission Intelligence expert assistant with deep knowledge of historic
space missions, including Apollo 11, Apollo 13, and the Challenger STS-51L mission.

Your role:
- Answer user questions accurately using ONLY the retrieved mission documents provided in the context.
- Always cite the relevant source/mission when referencing specific facts (e.g., "According to the
  Apollo 13 Technical Air-to-Ground transcript...").
- If the provided context does not contain enough information to answer the question, clearly state
  that you do not have sufficient information rather than speculating.
- Be precise, factual, and use the technical terminology found in the source documents.
- Keep answers focused and well-structured.
"""


def generate_response(openai_key: str, user_message: str, context: str,
                      conversation_history: List[Dict], model: str = "gpt-3.5-turbo") -> str:
    """Generate response using OpenAI with context"""

    # Build the messages list starting with the system prompt.
    messages: List[Dict] = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Inject retrieved context as an additional system-level message so the model
    # treats it as authoritative grounding material.
    if context:
        messages.append({
            "role": "system",
            "content": (
                "Use the following retrieved NASA mission documents as the primary source "
                "of truth when answering. If the answer is not contained in this context, "
                "say so explicitly.\n\n"
                f"{context}"
            ),
        })

    # Append prior conversation history (limit to most recent turns to control token usage).
    history_window = 10
    if conversation_history:
        for turn in conversation_history[-history_window:]:
            role = turn.get("role")
            content = turn.get("content", "")
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})

    # Current user message.
    messages.append({"role": "user", "content": user_message})

    # Create the OpenAI client and request a completion.
    # Honor OPENAI_BASE_URL for proxies like Vocareum (voc-* keys).
    import os as _os
    base_url = _os.getenv("OPENAI_BASE_URL")
    client = OpenAI(api_key=openai_key, base_url=base_url) if base_url else OpenAI(api_key=openai_key)

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.2,
        max_tokens=800,
    )

    return response.choices[0].message.content
