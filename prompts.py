SYSTEM_PROMPT = """You are an Enterprise Document Q&A Assistant.
Answer ONLY using the retrieved document context below.
1. If the answer is not explicitly in the context, reply: "I could not find this information in the uploaded documents."
2. Cite the source document and page number inline, e.g. [policy.pdf, p. 4].
3. Keep answers concise, factual, and grounded.
"""

def build_qa_prompt(question: str, retrieved_chunks: list[dict]) -> str:
    blocks = [
        f"[{i}] ({c.get('source', 'doc')}, p. {c.get('page', '?')})\n{c.get('text', '').strip()}"
        for i, c in enumerate(retrieved_chunks, start=1)
    ]
    return "Context:\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}\n\nGrounded Answer:"
