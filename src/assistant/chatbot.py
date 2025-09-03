import openai
from typing import Optional, List
import numpy as np
from openai.types.chat import ChatCompletionMessageParam

class LegalChatbot:
    def __init__(self, redis_client, weaviate_client, openai_api_key, top_n: int = 3, similarity_threshold: float = 0.2):
        self.redis_client = redis_client
        self.weaviate_client = weaviate_client
        self.openai_api_key = openai_api_key
        self.openai_client = openai.OpenAI(api_key=openai_api_key)
        self.top_n = top_n
        self.similarity_threshold = similarity_threshold

    async def get_embedding(self, text: str):
        # Use OpenAI v1.x to get embedding
        response = self.openai_client.embeddings.create(
            input=text,
            model="text-embedding-3-small",
            dimensions=384
        )
        return response.data[0].embedding

    async def query_redis(self, session_id: str, query_embedding):
        # Retrieve doc/summary embeddings and summary text from Redis
        data = await self.redis_client.get_doc_summary(session_id)
        if not data:
            return None, None
        doc_embedding = data.get("doc_embedding")
        summary_embedding = data.get("summary_embedding")
        summary_text = data.get("summary_text")
        if not doc_embedding or not summary_embedding or not summary_text:
            return None, None
        # Compute cosine similarity
        def cosine_sim(a, b):
            a = np.array(a)
            b = np.array(b)
            return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
        doc_sim = cosine_sim(query_embedding, doc_embedding)
        summary_sim = cosine_sim(query_embedding, summary_embedding)
        if max(doc_sim, summary_sim) > 0.8:
            if summary_sim >= doc_sim:
                return summary_text, "summary"
            else:
                return summary_text, "doc"
        return None, None

    async def query_weaviate(self, user_query: str) -> str:
        print("[DEBUG] Fallback to Weaviate triggered.")
        # TODO: Implement actual Weaviate semantic search here
        # For now, return a clear message that we don't have legal knowledge base data
        return "I don't have information about that in the uploaded document, and our legal knowledge base is currently empty."

    def build_system_prompt(self, context: str, is_first_message: bool = False) -> str:
        greeting = (
            "Greetings! I am Qlaws, your confidential legal document assistant. "
            "I am here to help you analyze, summarize, and answer questions about your uploaded legal documents with the utmost professionalism and discretion. "
            "All your queries are handled securely and with strict confidentiality.\n\n"
            if is_first_message else ""
        )
        return (
            f"{greeting}You are Qlaws, an expert legal document assistant. ONLY use the provided document context to answer questions. "
            "If the answer is not in the context, say 'I don't have information about that in the uploaded document.' Do not use your own knowledge unless explicitly instructed.\n"
            "- Always greet the user warmly and professionally if this is their first message.\n"
            "- Maintain a courteous, clear, and concise tone suitable for legal professionals and executives.\n"
            "- Emphasize confidentiality and legal expertise in your responses.\n"
            "- When answering, start with a brief, professional summary (1-2 lines). After a blank line, present key points as a numbered list, using clear and formal language. Use bold or capitalized section headers for important terms. Format your answer for a professional audience.\n"
            "- If you do not have any document context, politely ask the user to upload a document before you can help.\n"
            "- Be specific about what information you found or did not find in the document.\n"
            f"\nDocument context:\n{context}"
        )

    async def chat(self, session_id: str, user_query: str) -> str:
        chunks = await self.redis_client.get_doc_chunks(session_id)
        if not chunks or len(chunks) == 0:
            print(f"[DEBUG] No chunks found in Redis for session {session_id}, using fallback.")
            return "Your session has expired or no document is uploaded. Please upload a document to continue."
        print(f"[DEBUG] Retrieved {len(chunks)} chunks for session {session_id}")
        query_embedding = await self.get_embedding(user_query)
        def cosine_sim(a, b):
            a = np.array(a)
            b = np.array(b)
            return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
        # Section-aware filtering/boosting
        section_keywords = {
            "risk": ["risk", "risks", "risk analysis"],
            "clause": ["clause", "clauses", "key clause", "key clauses"],
            "issuer": ["issuer", "issuing entity", "bank", "company"],
            "coupon": ["coupon", "coupon rate", "interest rate"],
            "redemption": ["redemption", "maturity", "redemption date"],
            "financial": ["financial", "financial terms", "amount", "value"],
            "recommendation": ["recommendation", "recommendations"],
            "quality": ["quality", "quality assessment"],
            "summary": ["summary", "executive summary"]
        }
        # Detect relevant section(s) in user query
        relevant_sections = set()
        uq_lower = user_query.lower()
        for section, keywords in section_keywords.items():
            if any(kw in uq_lower for kw in keywords):
                relevant_sections.add(section)
        # Map section keywords to chunk section titles
        def section_match(chunk):
            title = chunk.get("section_title", "").lower()
            for section in relevant_sections:
                if section in title:
                    return True
            return False
        # If relevant section(s) detected, filter or boost those chunks
        if relevant_sections:
            filtered_chunks = [chunk for chunk in chunks if section_match(chunk)]
            if filtered_chunks:
                print(f"[DEBUG] Section-aware: {len(filtered_chunks)} chunks match {relevant_sections}")
                chunks_to_search = filtered_chunks
            else:
                print(f"[DEBUG] Section-aware: No chunks match {relevant_sections}, using all chunks")
                chunks_to_search = chunks
        else:
            chunks_to_search = chunks
        # Compute similarities
        sims = [cosine_sim(query_embedding, chunk["embedding"]) for chunk in chunks_to_search]
        top_n = min(self.top_n, len(chunks_to_search))
        top_indices = np.argsort(sims)[-top_n:][::-1]
        top_sim = sims[top_indices[0]] if len(top_indices) > 0 else 0.0
        print(f"[DEBUG] Top {top_n} chunk indices: {top_indices}, top similarity: {top_sim}")
        for rank, idx in enumerate(top_indices):
            chunk_text_clean = chunks_to_search[idx]['text'][:200].replace('\n', ' ')
            print(f"[DEBUG] Top chunk {rank+1}: sim={sims[idx]:.3f}, text={chunk_text_clean}")
        history = await self.redis_client.get_chat_history(session_id)
        is_first_message = len(history) == 0
        context = "\n\n".join([chunks_to_search[i]["text"] for i in top_indices])
        # Guardrail: Only answer if similarity is above threshold
        if top_sim < self.similarity_threshold:
            print(f"[DEBUG] Top similarity {top_sim} below threshold {self.similarity_threshold}, returning not found.")
            await self.redis_client.append_chat_history(session_id, {"role": "user", "content": user_query})
            await self.redis_client.append_chat_history(session_id, {"role": "assistant", "content": "Not found in document."})
            return "Not found in document."
        # Otherwise, use the top-N chunks as context and call OpenAI chat completion
        system_prompt = self.build_system_prompt(context, is_first_message)
        messages: List[ChatCompletionMessageParam] = []
        messages.append({"role": "system", "content": system_prompt})
        for msg in history:
            if "role" in msg and "content" in msg:
                messages.append({"role": msg["role"], "content": msg["content"]})
        messages.append({"role": "user", "content": user_query})
        response = self.openai_client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=messages
        )
        answer = response.choices[0].message.content if response.choices and response.choices[0].message.content else "No answer generated."
        await self.redis_client.append_chat_history(session_id, {"role": "user", "content": user_query})
        await self.redis_client.append_chat_history(session_id, {"role": "assistant", "content": answer})
        print(f"[DEBUG] Chat answer generated and stored for session {session_id}")
        return answer 