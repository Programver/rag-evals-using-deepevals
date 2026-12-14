import json
from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
)

from src.rag_pipeline import RagPipeline

load_dotenv()

GOLDEN_PATH = "goldens/faithfulness_dataset.json"   # reuse the queries
JUDGE_MODEL = "gpt-4o-mini"
THRESHOLD = 0.7


# 1. LOAD queries (we only need the queries — context comes from the pipeline now)
with open(GOLDEN_PATH) as f:
    goldens = json.load(f)


# 2. RUN THE FULL PIPELINE per query, build a test case from LIVE output
rag = RagPipeline()
test_cases = []
for g in goldens:
    result = rag.invoke(g["query"])          # retrieve → rerank → generate

    test_cases.append(
        LLMTestCase(
            input=g["query"],
            actual_output=result["answer"],       # what the generator produced
            retrieval_context=result["context"],  # what the RETRIEVER returned
        )
    )


# 3. THE THREE TRIAD METRICS
metrics = [
    ContextualRelevancyMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
    FaithfulnessMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
    AnswerRelevancyMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
]


# 4. EVALUATE
evaluate(test_cases=test_cases, metrics=metrics)



"""
8. CHUNK-LEVEL EVALUATION VS CLAIM-LEVEL EVALUATION
----------------------------------------------------

IMPORTANT OBSERVATION:

A RAG application may achieve high scores (e.g. > 0.85)
on the following metrics:

- Contextual Recall
- Contextual Precision
- Faithfulness
- Answer Relevancy

But its Contextual Relevancy score might still be very low
(e.g. 0.42).

One possible reason is NOISE WITHIN CHUNKS.

A. CHUNK-LEVEL EVALUATION
--------------------------

Metrics such as Contextual Recall and Contextual Precision
evaluate the relevance of retrieved chunks at a broader level.

Contextual Recall:
- Checks whether the retrieved context contains the claims
  needed to support the ideal answer.
- Focuses on whether the required information was retrieved.

Contextual Precision:
- Checks whether retrieved chunks are relevant to answering
  the question, considering their ranking.
- Rewards relevant chunks appearing higher in the ranking.

IMPORTANT:
These metrics do not necessarily penalize every irrelevant
statement present inside an otherwise useful chunk.

B. CLAIM-LEVEL EVALUATION
--------------------------

Contextual Relevancy evaluates how much of the retrieved
context is relevant to answering the user's question.

Example:

Suppose a retrieved chunk contains five claims:

Claim 1: Relevant to the question.
Claim 2: Relevant to the question.
Claim 3: Irrelevant information.
Claim 4: Irrelevant information.
Claim 5: Irrelevant information.

Only 2 out of 5 claims are relevant.

Simplified illustration:

Contextual Relevancy = 2/5 = 0.40 (40%)

Even though the chunk contains useful information,
it also introduces considerable irrelevant information.

C. WHY CAN THIS HAPPEN?

- A chunk may contain the answer to the user's question.
- However, it may also contain unrelated information.
- Chunk-level metrics can recognize the chunk as useful.
- But irrelevant statements inside that chunk can reduce
  Contextual Relevancy.

D. KEY DIFFERENCE
------------------

Chunk-level evaluation:
Checks whether retrieved chunks contain useful information.

Claim-level evaluation:
Checks how much of the retrieved information is actually
relevant to answering the user's question.

KEY TAKEAWAY:

A retrieved chunk can be relevant overall but still contain
a considerable amount of irrelevant information (noise).

Therefore, high Contextual Recall and Contextual Precision
do not necessarily guarantee high Contextual Relevancy.

Reducing noise within individual chunks can help improve
Contextual Relevancy.

====================================================
END OF NOTES
====================================================
"""
