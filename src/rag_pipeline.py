from src.reranker import RerankingRetriever
from src.generator import generate


class RagPipeline:
    def __init__(self, fetch_k=10, top_k=5):
        # one retriever instance — loads the store + reranker model once
        self.retriever = RerankingRetriever(fetch_k=fetch_k, top_k=top_k)

    def invoke(self, query: str) -> dict:
        # 1. RETRIEVE: over-fetch then rerank down to top_k Documents
        docs = self.retriever.invoke(query)

        # 2. UNPACK: generator wants list[str], the triad wants the same strings
        context = [doc.page_content for doc in docs]

        # 3. GENERATE: grounded answer from the retrieved context
        answer = generate(query, context)

        # return all three legs of the triad so the eval harness can score them
        return {
            "query": query,
            "context": context,
            "answer": answer,
        }


# quick manual smoke test: python -m src.rag_pipeline
if __name__ == "__main__":
    rag = RagPipeline()
    result = rag.invoke("what is drift and why does it matter after deployment?")
    print("QUERY:  ", result["query"])
    print("ANSWER: ", result["answer"])
    print("\nCONTEXT CHUNKS:")
    for i, chunk in enumerate(result["context"]):
        print(f"  [{i}] {chunk[:120]}...")



"""
7. CONTEXTUAL RELEVANCY EVALUATION
-----------------------------------

Contextual Relevancy is a REFERENCE-FREE metric.
It does not require an ideal answer from the Golden Dataset.

EVALUATION PROCESS:

Step 1: Take the user's question.

Step 2: Retrieve the top K chunks from the vector database.
        Example: K = 5.

Step 3: Pass the following to an LLM judge:
        - User's question.
        - All five retrieved chunks.

Step 4: The LLM judge breaks the retrieved context into
        individual statements or claims.

Step 5: For each claim, the judge checks whether it is
        relevant to answering the user's question.

EXAMPLE:

Question:
"What is regression testing?"

Suppose the five retrieved chunks collectively contain
15 individual claims.

The LLM judge evaluates all 15 claims.

Suppose:
- 12 claims are relevant.
- 3 claims are irrelevant.

Contextual Relevancy (simplified illustration):

= Relevant Claims / Total Claims

= 12/15 = 0.80 (80%)

EVALUATING THE ENTIRE RAG PIPELINE:

- Repeat the evaluation for every question in the
  evaluation dataset.
- Calculate the Contextual Relevancy score for each question.
- Average the scores across all questions.

The resulting average represents the overall
Contextual Relevancy score of the RAG application.

IMPORTANT:
- No ideal/reference answer is required.
- The user's question and retrieved context are used.
- An LLM acts as a judge to evaluate contextual relevance.

KEY TAKEAWAY:
Contextual Relevancy measures how much of the retrieved
context is relevant to answering the user's question.

===================================================
END OF NOTES
===================================================
"""
