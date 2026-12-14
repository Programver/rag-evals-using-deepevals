"""
evals/eval_generator.py
=======================
Component-level evaluation of the GENERATOR, in isolation.

Faithfulness: of the claims in the generated answer, how many are supported
by the context it was given? (Did the generator make things up?)

ISOLATION: we feed the generator the GOLDEN context (the known-good chunks
from the faithfulness dataset), NOT the retriever's output. So a low score
is purely the generator's fault — the context was already correct.

    python -m evals.eval_generator
"""

import json
from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric

from src.generator import generate   # your generator: generate(query, context) -> answer

load_dotenv()

GOLDEN_PATH = "goldens/faithfulness_dataset.json"
JUDGE_MODEL = "gpt-4o-mini"
THRESHOLD = 0.7


# 1. LOAD the faithfulness golden set (query + ideal_context)
with open(GOLDEN_PATH) as f:
    goldens = json.load(f)


# 2. RUN THE GENERATOR on the GOLDEN context (isolation), build one test case each
test_cases = []
for g in goldens:
    context = g["ideal_context"]              # known-good context (list of chunk strings)
    answer = generate(g["query"], context)    # RUN the generator -> actual_output

    test_cases.append(
        LLMTestCase(
            input=g["query"],
            actual_output=answer,             # the generated answer we're judging
            retrieval_context=context,        # faithfulness checks the answer against THIS
            # no expected_output — faithfulness never reads it
        )
    )


# 3. THE METRIC — decomposes actual_output into claims, attributes each to context
metrics = [FaithfulnessMetric(
    threshold=THRESHOLD,
    model=JUDGE_MODEL,
    include_reason=True,   # prints WHY each score — shows which claims were unsupported
),
AnswerRelevancyMetric(
    threshold=THRESHOLD, 
    model=JUDGE_MODEL, 
    include_reason=True)
]


# 4. EVALUATE — runs the metric on every case, prints a report
evaluate(test_cases=test_cases, metrics=metrics)

# python3 -m evals.eval_generator
# run as module so that imports work from project root (src/ is a sibling of evals/)


"""
5. HOW TO IMPROVE GENERATOR PERFORMANCE
----------------------------------------

There are two primary ways to improve a Generator:

1. Use a better or more capable LLM model.
2. Improve the System Prompt.

PRACTICAL APPROACH: ITERATIVE PROMPT OPTIMIZATION
--------------------------------------------------

We can use the DeepEval library to evaluate our current
Generator and identify its weaknesses.

Step 1: INITIAL EVALUATION
- Run the Generator through DeepEval.
- Evaluate it using metrics such as:
    a. Faithfulness
    b. Answer Relevancy

Step 2: IDENTIFY FAILURE POINTS
- DeepEval provides evaluation scores and reasons for failures.
- Collect the failed test cases and their underlying reasons.

Step 3: IMPROVE THE SYSTEM PROMPT
- Provide the following to an advanced LLM (e.g., Claude):
    a. Current System Prompt.
    b. DeepEval failure cases.
    c. Reasons behind those failures.
- Ask the LLM to suggest improvements to the System Prompt
  that address the identified weaknesses.

Step 4: IMPLEMENT THE CHANGES
- Review the suggested improvements.
- Make the necessary changes to the System Prompt.
- Run the Generator again with the updated prompt.

Step 5: REPEAT THE EVALUATION
- Evaluate the updated Generator using DeepEval again.
- Identify any new failure cases.
- Provide the new failures and updated System Prompt
  to Claude for further improvements.

Step 6: ITERATIVE IMPROVEMENT
- Repeat this process over multiple iterations.
- Gradually improve the System Prompt.
- Aim to achieve better Faithfulness and Answer Relevancy
  scores without introducing new failures.

OVERALL WORKFLOW:

Initial Generator
       |
       v
DeepEval Evaluation
       |
       v
Identify Failure Cases and Reasons
       |
       v
Provide Failures + System Prompt to Claude
       |
       v
Improve System Prompt
       |
       v
Run Generator Again
       |
       v
Repeat Evaluation
       |
       v
Iterative Improvement

KEY TAKEAWAY:
Generator optimization is an iterative process.
Evaluate -> Identify Failures -> Improve Prompt -> Evaluate Again.

The ultimate goal is to achieve consistently better
Faithfulness and Answer Relevancy scores.

====================================================
END OF NOTES
====================================================
"""


"""
6. TRACKING EVALUATIONS USING CONFIDENT AI
-------------------------------------------

- Create a free account on the Confident AI website.
- Obtain the Confident AI API Key from your dashboard.
- Configure authentication as instructed by the platform.
- Run evaluations using DeepEval.
- Type `deepeval view` in the terminal to access
  the evaluation dashboard.

The dashboard allows us to:
- Track evaluation scores across iterations.
- Compare different System Prompt versions.
- Inspect failed test cases and their reasons.

This helps us monitor iterative Generator improvements.

"""
