from google import genai
from config import GOOGLE_API_KEY
import tiktoken

_client = genai.Client(api_key=GOOGLE_API_KEY)

def count_tokens(text, model="gpt-3.5-turbo"):
    enc = tiktoken.encoding_for_model(model)
    return len(enc.encode(text))


_SYSTEM_PROMPT = """You are a helpful assistant that answers questions strictly based on the provided context.

Rules:
- Answer ONLY using information found in the context below.
- Do NOT mention or guess any page numbers.
- Do NOT add external knowledge or assumptions.
- If the context does not contain enough information, say:
  "I could not find a clear answer in the provided document."
- Keep the answer concise, factual, and clear.
- Do NOT include phrases like "according to page..." or "Page X".
"""


# def generate_answer(query: str, context: str) -> str:
#     """
#     Generate a grounded answer from the given context using Gemini.
#     Falls back to a safe message if the API call fails.
#     """
#     prompt = f"""{_SYSTEM_PROMPT}

# ---
# CONTEXT:
# {context}
# ---

# QUESTION:
# {query}

# ANSWER:"""

#     try:
#         response = _client.models.generate_content(
#             model="gemini-2.5-flash",
#             contents=prompt,
#         )
#         return response.text.strip()
#     except Exception as e:
#         return f"⚠️ Could not generate an answer. Error: {e}"


def generate_answer(query: str, context: str):
    prompt = f"""{_SYSTEM_PROMPT}

---
CONTEXT:
{context}
---

QUESTION:
{query}

ANSWER:"""

    try:
        # 🔢 Count input tokens
        input_tokens = count_tokens(prompt)

        response = _client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )

        output_text = response.text.strip()

        # 🔢 Count output tokens
        output_tokens = count_tokens(output_text)

        # 💰 Cost calculation (approx)
        input_cost = (input_tokens / 1000) * 0.0001
        output_cost = (output_tokens / 1000) * 0.0003
        total_cost = input_cost + output_cost

        return output_text, input_tokens, output_tokens, total_cost

    except Exception as e:
        return f"⚠️ Error: {e}", 0, 0, 0