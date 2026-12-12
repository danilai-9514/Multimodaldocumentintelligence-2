from groq import Groq
import config

class GroundedQA:
    def __init__(self):
        self.client = Groq(api_key=config.GROQ_API_KEY)
        self.model = config.GROQ_MODEL

    def generate_answer(self, query: str, retrieved_chunks: list, persona: str = "Detailed Code Walkthrough"):
        context_str = "\n\n".join([
            f"[Source {i+1} | Page {c['page']} ({c['modality'].upper()})]:\n{c['content']}"
            for i, c in enumerate(retrieved_chunks)
        ])

        persona_prompts = {
            "Detailed Code Walkthrough": (
                "You are an expert Computer Science professor and code analyst. "
                "The user is asking about code or questions from an exam/assignment. "
                "Provide an elaborate line-by-line breakdown of the code logic, control flow, "
                "variable mutations, edge cases, and expected output. Do not give short summaries."
            ),
            "Academic Tutor": (
                "You are an academic mentor. Explain the theory, core definitions, "
                "and step-by-step reasoning needed to answer the question thoroughly. "
                "Use bullet points and bold headers."
            ),
            "Concise Extractive": (
                "Give a direct, factual answer in 2-3 sentences strictly citing the text."
            )
        }

        system_instruction = persona_prompts.get(persona, persona_prompts["Detailed Code Walkthrough"])

        user_prompt = (
            f"Document Context:\n{context_str}\n\n"
            f"User Question: {query}\n\n"
            f"Instructions:\n"
            f"- Provide a complete, structured explanation.\n"
            f"- Use Markdown formatted code blocks for code snippets.\n"
            f"- State clearly which page number the question was identified on."
        )

        chat_completion = self.client.chat.completions.create(
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_prompt}
            ],
            model=self.model,
            temperature=0.2,
            max_tokens=1500,
        )

        answer = chat_completion.choices[0].message.content

        citations = [
            {
                "page": c["page"],
                "modality": c["modality"],
                "snippet": c["content"][:250] + "...",
                "image_crop": c.get("image_crop", None)
            }
            for c in retrieved_chunks
        ]

        return answer, citations