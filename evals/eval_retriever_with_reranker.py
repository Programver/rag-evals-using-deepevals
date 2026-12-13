import json

from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import ContextualRecallMetric, ContextualPrecisionMetric

from src.reranker import RerankingRetriever

load_dotenv()

GOLDEN_PATH = "goldens/retriever_goldens.json"
JUDGE_MODEL = "gpt-4.1-mini"  
THRESHOLD = 0.7


# 1. LOAD the golden set --- the fixed, human-authored truth
with open(GOLDEN_PATH) as f:
    goldens = json.load(f)


# 2. RUN THE RETRIEVER on each question to fill retrieval_context,
#    then build one test case per golden.
retriever = RerankingRetriever()

test_cases = []

for g in goldens:
    retrieved = retriever.invoke(g["query"])
    retrieval_context = [doc.page_content for doc in retrieved]

    test_cases.append(
        LLMTestCase(
            input=g["query"],
            expected_output=g["ideal_answer"],
            retrieval_context=retrieval_context,
            actual_output="(generator not evaluated in this run)",
        )
    )


# 3. THE METRICS --- recall (did we miss?) and precision (ranked well?)
metrics = [
    ContextualRecallMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
    ContextualPrecisionMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
]


# 4. EVALUATE --- every metric on every case, batched + parallel, with a printed report
evaluate(
    test_cases=test_cases,
    metrics=metrics,
    hyperparameters={
        "retriever": "base_k5",          # vs "reranked" when you swap it in
        "embedding_model": "text-embedding-3-small",
        "chunk_size": 1000,
        "chunk_overlap": 150,
        "top_k": 5,
        "judge_model": JUDGE_MODEL,
        "golden_set": GOLDEN_PATH,
    },
)

"""
RETRIEVER EVALUATION - EXPERIMENTATION AND OPTIMIZATION

Initially, we built the retriever evaluation pipeline using a baseline
retriever (base_k5) with the following configuration:
- Embedding model: text-embedding-3-small
- Chunk size: 750
- Chunk overlap: 100
- Top-K: 5

We then performed iterative experiments (trial and error) to improve
Contextual Recall and Contextual Precision.

Changes made during optimization:

1. CHUNKING:
   - Increased chunk size from 750 to 1000.
   - Increased chunk overlap from 100 to 150.

2. TOP-K:
   - increased retrieved chunks from 3 to 5 to improve precision.

3. EMBEDDING MODEL:
   - Switched from text-embedding-3-small to text-embedding-3-large.

4. RERANKING:
   - Replaced the baseline retriever (base_k5) with a
     reranking-based retriever to improve the relevance and
     ordering of retrieved documents.

All configurations were evaluated using DeepEval's:
- Contextual Recall
- Contextual Precision

The same golden dataset was used across experiments to maintain
consistency in evaluation.

Finally, based on iterative experimentation and comparison of
evaluation results, we selected the optimized retriever configuration.
"""