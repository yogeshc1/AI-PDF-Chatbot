"""Ask Gemini a question using retrieved PDF chunks."""

import os

GEMINI_MODEL = "gemini-3.7-flash"

NOT_FOUND_MESSAGE = "I couldn't find this information in the uploaded PDF."


class ChatbotError(Exception):
    pass


def get_api_key():
    return os.getenv("GOOGLE_API_KEY", "").strip()


def api_key_instructions():
    return (
        "GOOGLE_API_KEY is not set.\n\n"
        "1. Create a key at https://aistudio.google.com/apikey\n"
        "2. Create a .env file\n"
        "3. Add GOOGLE_API_KEY=your_key_here\n"
        "4. Restart the application."
    )


def build_prompt(question, sources):
    context = "\n\n".join(
        f"Page {s['page_number']}:\n{s['text']}"
        for s in sources
    )

    return f"""
Answer the question using ONLY the PDF context below.

If the answer is not available in the context, say:
{NOT_FOUND_MESSAGE}

Keep the answer simple and clear.

PDF Context:
{context}

Question: {question}
Answer:
"""


def answer_question(question, sources):

    if not sources:
        return NOT_FOUND_MESSAGE

    api_key = get_api_key()

    # If API key is missing, show PDF text instead
    if not api_key:
        return fallback_answer(sources)

    try:
        from google import genai

        client = genai.Client(api_key=api_key)

        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=build_prompt(question, sources)
        )

        answer = (getattr(response, "text", None) or "").strip()

        if answer:
            return answer

    except Exception as e:
        print("Gemini Error:", e)

    # Fallback if Gemini is unavailable
    return fallback_answer(sources)


def fallback_answer(sources):
    """Display relevant PDF text if Gemini is unavailable."""

    text = "\n\n".join(
        source["text"] for source in sources[:2]
    )

    return (
        "⚠️ AI generation is temporarily unavailable.\n\n"
        "Here is the relevant information retrieved from your PDF:\n\n"
        + text
    )