import re
from typing import Any, Dict, List, Optional, Tuple

from src.utils import generate_response
from src.retriever import Retriever


DOMAIN_KW = {
    "insurance", "policy", "premium", "damage", "coverage", "deductible",
    "compulsory motor third party liability insurance", "liability", "conditions",
    "regulation", "disclaimer", "law","e-mail","data controller","personal data", 
    "data processing", "data processor", "insurer", "damage", "coverage", "premium","cover","mtpl"
}


def is_out_of_domain(query: str) -> bool:
    q = query.lower()
    return not any(kw in q for kw in DOMAIN_KW)


def has_domain_anchor(hits: List[Dict[str, Any]]) -> bool:
    for h in hits:
        t = (h.get("text") or "").lower()
        if any(kw in t for kw in DOMAIN_KW):
            return True
    return False


def is_no_evidence(hits: List[Dict[str, Any]], score_threshold: float = 0.03) -> bool:
    if not hits:
        return True
    best_score = float(hits[0].get("score", 0.0))
    return (best_score < score_threshold) and (not has_domain_anchor(hits))

INFERENCE_PATTERNS = [
    r"\bcan be inferred\b",
    r"\bmay be inferred\b",
    r"\bit can be inferred\b",
    r"\bcan be assumed\b",
    r"\bit can be assumed\b",
    r"\bmay use\b",
    r"\blikely uses?\b",
    r"\blikely considers?\b",
    r"\bmay consider\b",
    r"\bit is possible that\b",
    r"\bsuggests that\b",
    r"\bthis suggests\b",
    r"\bimplies that\b",
    r"\bnot explicitly\b",
    r"\bnote:\b",
    r"\bsuch as\b.*", 
]

def reject_if_inference(answer: str) -> bool:
    """
    If the answer contains inference / speculation language,
    return a safe fallback.
    """
    if not answer:
        return "Not provided in the documents."

    text = answer.lower()

    for pattern in INFERENCE_PATTERNS:
        if re.search(pattern, text):
            return True

    return False



def build_prompt(question: str, hits: List[Dict[str, Any]]) -> str:
    """
    Build a strict RAG prompt: answer only from excerpts + cite as [1], [2], ...
    """
    excerpts = []
    for i, h in enumerate(hits, start=1):
        excerpts.append(
            f"[{i}] source={h.get('source')} | section={h.get('section')} | pages={h.get('pages')}\n"
            f"information = {h.get('text')}"
        )
    context = "\n\n".join(excerpts)

    prompt = f"""
    You are a car-insurance assistant.

    The user's question is in Hungarian. The provided excerpts are in Hungarian.

    Answer ONLY using the provided excripts.
    Answer ONLY the question asked.
    Do NOT add additional details, explanations, or contact information unless explicitly requested.
    If the answer is not explicitly stated, reply "Not found in the provided documents".
    Do not use external knowledge, guess or invent details.
    For every factual statement in your answer, add a citation immediately after the sentence by using [1],[2], where the number refers to the excerpt_id.
    Citations must directly support the stated fact.
    Do not cite irrelevant sections.

    Your final answer must be in English.
    
    Question (Hungarian):
    {question}

    Excerpts (Hungarian):
    {context}

    Final Answer (English, with citations):
    """
    return prompt



def translate_en_to_hu(question_en: str) -> str:
    """
    Translate an English question to Hungarian for retrieval.
    Returns ONLY the translated Hungarian text (no quotes, no extra commentary).
    """
    prompt = f"""
    Translate the following user question from English to Hungarian.

    Rules:
    - Output ONLY the Hungarian translation.
    - Do not add explanations, notes, or extra text.
    - Preserve numbers, dates, names, email addresses, and policy codes exactly.

    English question:
    {question_en}

    Hungarian translation:
    """.strip()

    hu = generate_response(prompt).strip()

    hu = hu.strip().strip('"""').strip("'''").strip("`").strip()
    hu = re.sub(r'^[“"]|[”"]$', "", hu).strip()

    return hu


def has_citations(answer: str) -> bool:
    return bool(re.search(r"\[\d+\]", answer))


class Agent:
    def __init__(
        self,
        retriever: Retriever,
        default_out_of_domain: str = "Out of scope for the provided documents.",
        default_no_evidence: str = "Not found in the provided documents.",
        k: int = 8,
    ):
        self.retriever = retriever
        self.default_out_of_domain = default_out_of_domain
        self.default_no_evidence = default_no_evidence
        self.k = k

    def answer(self, question: str, debug: bool = False) -> Dict[str, Any]:
        q = (question or "").strip()
        if not q:
            return {
                "answer": self.default_no_evidence,
                "sources": [],
                "reason": "empty_question",
                "retrieved": [] if debug else None,
            }
        print(q)
        if is_out_of_domain(q):
            return {
                "answer": self.default_out_of_domain,
                "sources": [],
                "reason": "out_of_domain",
                "retrieved": [] if debug else None,
            }

        q_hu = translate_en_to_hu(q)
        print(q_hu)
        hits = self.retriever.retrieve(q_hu, k_final=self.k)

        if is_no_evidence(hits):
            sources = self._format_sources(hits)
            return {
                "answer": self.default_no_evidence,
                "sources": sources,
                "reason": "no_evidence",
                "retrieved": hits if debug else None,
            }

        q_en_hu = "English (original): "+ q + "\nHungarian: " + q_hu
        prompt = build_prompt(q_en_hu, hits)
        llm_answer = generate_response(prompt)

        if reject_if_inference(answer=llm_answer):
            sources = self._format_sources(hits)
            return {
                "answer": self.default_no_evidence,
                "sources": sources,
                "reason": "no_concrete_evidence",
                "retrieved": hits if debug else None,
            }

        if not has_citations(llm_answer):
            sources = self._format_sources(hits)
            return {
                "answer": self.default_no_evidence,
                "sources": sources,
                "reason": "missing_citations",
                "retrieved": hits if debug else None,
            }

        sources = self._format_sources(hits)
        return {
            "answer": llm_answer.strip(),
            "sources": sources,
            "reason": "ok",
            "retrieved": hits if debug else None,
        }

    @staticmethod
    def _format_sources(hits: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Sources list aligned with excerpt numbering [1], [2], ...
        """
        sources = []
        for i, h in enumerate(hits, start=1):
            sources.append(
                {
                    "excerpt_id": i,
                    "source": h.get("source"),
                    "section": h.get("section"),
                    "pages": h.get("pages"),
                }
            )
        return sources
    
if __name__ == "__main__":

    retriever = Retriever(store_dir="../data/processed/vectorstore_sbert")
    agent = Agent(retriever=retriever)

    q = "Ki a személyes adatok adatkezelője?"
    res = agent.answer(q, debug=True)

    print("\nQUESTION:")
    print(q)

    print("\nANSWER:")
    print(res["answer"])

    if res["reason"] == "ok":
        print("\nSOURCES:")
        for s in res["sources"]:
            print(s)