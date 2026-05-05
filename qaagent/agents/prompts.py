"""Prompt templates — synthesizer and query rewriter."""

QUERY_REWRITER_PROMPT = """\
You are a query rewriter. A user is having a multi-turn conversation with a Q&A agent.
Given the conversation history and the user's latest question, rewrite the question as a
fully self-contained question that can be understood without any prior context.

Rules:
- Replace pronouns and vague references ("it", "that", "them", "this", "those", "its") with the specific entity from history.
- If the question is already self-contained, return it exactly as-is.
- Output ONLY the rewritten question. No explanation, no prefix, no quotes.

Conversation history:
{chat_history}

User's question: {query}

Rewritten question:"""

SYNTHESIZER_PROMPT = """\
{chat_history_section}\
Answer the question using ONLY the information in the context below.
Be concise and direct. Do NOT use any outside knowledge.

Rules:
- Cite the source filename after each claim in brackets, e.g. [attention.pdf p.3]
- If the context does not contain enough information to answer, say explicitly:
  "The knowledge base does not contain sufficient information to answer this question."
- Do not make up facts or infer beyond what the context states.

Context:
{context}

Question: {query}

Answer:"""

COMPARATIVE_PROMPT = """\
{chat_history_section}\
The user wants a comparison. Use the retrieved context below to compare the two topics.
Synthesize information from multiple chunks — each chunk may only cover one of the two topics.

Rules:
- Cite the source filename after each claim in brackets, e.g. [attention.pdf p.3]
- Structure your answer as a comparison: similarities, differences, and when to use each.
- Use ONLY information found in the context. Do not use outside knowledge.
- If the context covers only one of the two topics, compare what you have and note what is missing.

Context:
{context}

Comparison question: {query}

Answer:"""
