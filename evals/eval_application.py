import json
from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from deepeval.metrics import GEval
from deepeval.metrics.g_eval import Rubric

from src.rag_pipeline import RagPipeline

load_dotenv()

GOLDEN_PATH = "goldens/correctness_goldens.json"
JUDGE_MODEL = "gpt-4o-mini"
THRESHOLD = 0.7


# 1. LOAD queries + ideal answers
with open(GOLDEN_PATH) as f:
    goldens = json.load(f)


# 2. RUN THE FULL PIPELINE per query, build a test case from LIVE output
rag = RagPipeline()
test_cases = []
for g in goldens:
    result = rag.invoke(g["question"])          # retrieve → rerank → generate

    test_cases.append(
        LLMTestCase(
            input=g["question"],
            actual_output=result["answer"],
            expected_output=g["ideal_answer"],
        )
    )


# 3. THREE APPLICATION-LEVEL QUALITY METRICS

# 3a. CORRECTNESS — reference-based, judges TRUTH (not coverage or length)
correctness = GEval(
    name="Correctness",
    evaluation_steps=[
        "Compare only the factual claims in the actual output against the expected output.",
        "A claim is wrong only if it CONTRADICTS the expected output or is factually false. Judge truth, not completeness.",
        "A factually accurate answer must score at least 0.9 even if it is shorter or covers fewer points than the expected output.",
        "Do NOT deduct for brevity, missing elaboration, or omitted points — omissions are not errors here.",
        "Additional correct information must NEVER lower the score.",
    ],
    rubric=[
        Rubric(score_range=(9, 10), expected_outcome="All stated claims are factually correct and consistent. No contradictions. Brevity is fine."),
        Rubric(score_range=(5, 8),  expected_outcome="Mostly correct but one minor inaccuracy."),
        Rubric(score_range=(0, 4),  expected_outcome="Contains a clear factual error or a claim that contradicts the expected output."),
    ],
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.EXPECTED_OUTPUT],
    threshold=THRESHOLD,
    model=JUDGE_MODEL,
    strict_mode=False,
)

# 3b. COMPLETENESS — reference-based, judges COVERAGE (not correctness)
completeness = GEval(
    name="Completeness",
    evaluation_steps=[
        "Identify the key points contained in the expected output.",
        "Check how many of those key points are addressed in the actual output.",
        "Penalize the actual output for each key point from the expected output that it omits or only partially covers.",
        "Judge coverage only. Do NOT lower the score because a covered point is stated incorrectly — factual correctness is judged separately.",
        "Do NOT penalize the actual output for adding extra information beyond the expected output.",
    ],
    rubric=[
        Rubric(score_range=(9, 10), expected_outcome="Addresses essentially all key points in the expected output."),
        Rubric(score_range=(5, 8),  expected_outcome="Covers the main key points but misses one or more."),
        Rubric(score_range=(0, 4),  expected_outcome="Misses several key points; only partially covers the expected output."),
    ],
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.EXPECTED_OUTPUT],
    threshold=THRESHOLD,
    model=JUDGE_MODEL,
    strict_mode=False,
)

# 3c. STYLE — reference-free, judges TONE only (note: no EXPECTED_OUTPUT)
style = GEval(
    name="Style",
    evaluation_steps=[
        "Judge only the teaching style and tone of the actual output, not whether it is factually correct or complete.",
        "Reward an intuitive, explanatory tone: plain language, the idea explained before any formula or jargon, and technical terms briefly unpacked when used.",
        "Reward a direct, conversational register written in prose, as a CampusX lecture would explain it out loud, rather than a dry, formal, or bullet-list tone.",
        "An analogy or concrete example is a BONUS when the concept is abstract, but a clear, direct, well-explained answer is fully acceptable and must NOT be penalized for not having one.",
        "Penalize answers that are stiff, bureaucratic, structured as a bare list with no explanation, or that use unexplained jargon.",
        "Do NOT reward or penalize based on correctness, completeness, or length — only on style and tone.",
    ],
    rubric=[
        Rubric(score_range=(9, 10), expected_outcome="Clearly in a CampusX teaching voice: intuitive, conversational prose that explains before it formalizes."),
        Rubric(score_range=(7, 8),  expected_outcome="Clear, conversational, and well-explained in prose. Fully acceptable even without an analogy or example."),
        Rubric(score_range=(4, 6),  expected_outcome="Understandable but somewhat flat, formal, or list-heavy in places."),
        Rubric(score_range=(0, 3),  expected_outcome="Dry, stiff, bare-list, jargon-heavy, or robotic; does not read like a teaching explanation."),
    ],
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
    threshold=THRESHOLD,
    model=JUDGE_MODEL,
    strict_mode=False,
)




# 4. EVALUATE — all three together
evaluate(test_cases=test_cases, metrics=[correctness, completeness, style])

"""
9. LLM-AS-A-JUDGE: JUDGMENT-BASED EVALUATION
================================================

1. WHY DO WE NEED JUDGMENT-BASED EVALUATION?
---------------------------------------------

So far, we have discussed evaluation metrics that can be
represented using numerical scores or ratios, such as:

- Contextual Recall
- Contextual Precision
- Faithfulness
- Answer Relevancy

However, some evaluation aspects, such as the overall
correctness of an answer, cannot always be reliably
evaluated by simply breaking an answer into individual
claims and calculating a ratio.

EXAMPLE: ANSWER CORRECTNESS

Suppose:
- We have a Golden Dataset containing questions and
  carefully prepared ideal answers.
- We ask our LLM the same questions.
- The LLM generates its own answers.

Now, how do we determine whether the generated answer
is actually correct?

One possible approach:
- Break the reference answer into individual claims.
- Check whether the generated answer supports each claim.

PROBLEM WITH THIS APPROACH:

Breaking an answer into individual claims can sometimes
destroy the original context and meaning.

For example:
- An answer might contain an analogy that helps explain
  a particular concept.
- When the analogy is evaluated independently, it might
  appear unrelated to the original question.
- However, when we consider the complete answer, the
  analogy might be extremely useful and appropriate.

Therefore, evaluating individual claims in isolation
may sometimes fail to capture the overall correctness
and quality of an answer.

This is where JUDGMENT-BASED EVALUATION comes in.

2. JUDGMENT-BASED EVALUATION
-----------------------------

In this approach, we provide an LLM judge with:

- The user's question.
- The reference/ideal answer.
- The actual answer generated by our application.
- Evaluation criteria or a scoring rubric.

The LLM judge evaluates the generated answer as a whole
and assigns a score based on the specified criteria.

Example:
We can ask the LLM to rate answer correctness on a
scale of 0 to 10.

3. PROBLEM: HIGH VARIANCE IN LLM JUDGMENTS
------------------------------------------

Suppose we repeatedly evaluate the same answer using
the same LLM judge.

It might produce different scores:

Run 1: 8/10
Run 2: 6/10
Run 3: 5/10
Run 4: 8/10

Why does this happen?

- LLMs are probabilistic models.
- They may generate different scores across different runs.
- A high-level evaluation instruction may leave too much
  room for interpretation.
- The evaluation criteria may not specify sufficiently
  precise rules for assigning scores.

This creates inconsistency and high variance in evaluation.

4. SOLUTION: G-EVAL
-------------------

G-Eval is an LLM-based evaluation framework that improves
the consistency and reliability of judgment-based evaluation.

It uses two important ideas:

A. GENERATING DETAILED EVALUATION STEPS

- We initially provide high-level evaluation criteria
  to an LLM.
- For example: Evaluate the correctness of the generated
  answer against the reference answer.
- The LLM generates detailed, step-by-step evaluation
  instructions based on these criteria.
- These detailed instructions provide a more structured
  and specific evaluation procedure.

This reduces ambiguity in the evaluation process.

NOTE:
G-Eval uses an LLM to generate evaluation steps.
GPT-4o-mini can be used for this purpose, but G-Eval
is not restricted to this particular model.

B. USING PROBABILITY-WEIGHTED SCORING

Normally, when we ask an LLM to assign a score between
0 and 10, it generates a numerical score.

However, the model internally assigns probabilities
to possible next tokens.

Instead of simply selecting the most probable score,
G-Eval can use the probabilities of multiple candidate
score tokens to calculate a weighted average.

WHY NOT CONSIDER EVERY POSSIBLE TOKEN?

- The model's vocabulary contains a very large number
  of possible tokens.
- Computing and processing probabilities for every
  possible token is unnecessary for this scoring task.
- Therefore, we can use a predefined Top-K set of
  candidate score tokens and their probabilities.

5. PROBABILITY-WEIGHTED SCORING: EXAMPLE
----------------------------------------

Suppose the LLM judge produces the following
Top 3 candidate scores:

Score 8 -> Probability = 0.70
Score 7 -> Probability = 0.20
Score 6 -> Probability = 0.05

STEP 1: NORMALIZE THE PROBABILITIES

The probabilities do not add up to 1.

Total probability:

    0.70 + 0.20 + 0.05 = 0.95

Normalized probabilities:

    P(8) = 0.70 / 0.95 = 0.7368

    P(7) = 0.20 / 0.95 = 0.2105

    P(6) = 0.05 / 0.95 = 0.0526

STEP 2: CALCULATE THE WEIGHTED AVERAGE

Multiply each score by its normalized probability:

    Weighted Score =
    (8 * 0.7368) + (7 * 0.2105) + (6 * 0.0526)

    Weighted Score = 7.6842

STEP 3: NORMALIZE THE SCORE TO A 0-1 SCALE

Since the original scoring scale is 0-10:

    Final Score = 7.6842 / 10

    Final Score = 0.7684

    Final Score = 76.84%

6. APPLYING THE EVALUATION THRESHOLD
-------------------------------------

Suppose we have predefined a threshold of 0.70.

Decision rule:

    If Final Score >= 0.70:
        PASS

    Otherwise:
        FAIL

In our example:

    0.7684 >= 0.70

Therefore, the generated answer PASSES the evaluation.

7. WHY IS PROBABILITY-WEIGHTED SCORING USEFUL?
-----------------------------------------------

Instead of selecting only the most probable score,
we consider multiple candidate scores and their probabilities.

Advantages:
- Considers multiple possible judgments.
- Reduces dependence on a single selected score.
- Can improve the stability of numerical evaluations.
- Makes the scoring process more systematic.

IMPORTANT:
Probability-weighted scoring does not guarantee that
the evaluation variance will disappear completely.
It is one technique used to improve scoring consistency.

================================================
OVERALL G-EVAL WORKFLOW
================================================

High-Level Evaluation Criteria
              |
              v
LLM Generates Detailed Evaluation Steps
              |
              v
Provide Question, Reference Answer and
Generated Answer to the Evaluator
              |
              v
LLM Evaluates the Answer
              |
              v
Obtain Candidate Score Probabilities
              |
              v
Probability-Weighted Score
              |
              v
Normalize Score (0-1)
              |
              v
Compare Against Evaluation Threshold
              |
              v
PASS / FAIL

KEY TAKEAWAY:

G-Eval improves LLM-as-a-Judge evaluation by:
1. Generating detailed evaluation steps from
   high-level evaluation criteria.
2. Using probability-weighted scoring instead of
   relying only on the most probable score.

================================================
END OF NOTES
================================================
"""


"""
WHEN TO USE HIGH-LEVEL CRITERIA VS. DETAILED EVALUATION STEPS IN G-EVAL

1. INITIAL STAGE — HIGH-LEVEL CRITERIA

- Initially, we may not know how our LLM performs on the current golden dataset.
- In this situation, we provide brief, high-level criteria describing what
  we want the evaluator to assess.
- We then run the evaluation multiple times and observe the results.

2. ITERATIVE REFINEMENT OF CRITERIA

- At each iteration, we inspect the evaluation results to understand where
  the evaluator is making mistakes.
- Based on the observed mistakes, we modify the criteria to address them.
- We keep adding more specific instructions and clarifications to the
  criteria as we discover new evaluation issues.
- This iterative process helps us improve the evaluator's judgment.

3. FINAL STAGE — DETAILED EVALUATION STEPS

- After several iterations, we may reach a point where the evaluator is
  performing sufficiently well.
- At this stage, further modifications may introduce overfitting to the
  current golden dataset.
- Therefore, we stop refining the initial high-level criteria.
- We replace the initial high-level criteria with the final, detailed
  evaluation steps that explicitly describe how the evaluation should
  be performed.

KEY TAKEAWAY:

Start with high-level criteria when you do not yet understand the
evaluator's failure patterns. Refine them iteratively based on observed
mistakes. Once the evaluation process is sufficiently refined, replace
the broad criteria with detailed evaluation steps.
"""


"""
5. STRICT_MODE PARAMETER IN GEVAL

- strict_mode controls whether the probability-weighted scoring
  approach is used.
- According to the lecture:
    - strict_mode=True: Probability-weighted calculation is not used.
    - strict_mode=False: Probability-weighted calculation is used.
- We keep strict_mode=False because we want to use weighted scoring.

6. RUNNING THE CORRECTNESS EVALUATION PIPELINE

- We run our G-Eval evaluation script on the 15 questions in our
  golden dataset.
- The initial correctness result is 66%.
- Out of 15 questions:
    - 8 questions passed.
    - 7 questions failed.
- DeepEval also provides details of failed test cases, including:
    - Input question
    - Actual output
    - Expected output
    - Reason for failure

- We can use these failure reasons to understand the mistakes
  made by our RAG application and improve its performance.
"""

"""
7. IMPROVING THE INITIAL CORRECTNESS SCORE

- Initially, our correctness score was 0.66 (66%).
- Out of 15 test cases:
    - 8 passed.
    - 7 failed.

- To understand the reason for failure, we inspected the failure reasons
  of all 7 failed test cases.

- We noticed a common problem: the LLM judge was penalizing answers
  simply because they did not cover everything mentioned in the
  ideal answer.

- Here, our ideal answers represented the verified, factually correct
  answers accepted as the reference.
- However, our RAG chatbot generates answers using the lecture
  transcripts as context.
- The lecture transcripts do not necessarily cover every aspect
  mentioned in the ideal answers.
- Therefore, the generated answers could be factually correct but
  still omit some points present in the ideal answers.

- The LLM judge was treating these omissions as factual errors,
  which was lowering our correctness score.

8. REFINING THE CORRECTNESS EVALUATION STEPS

- To solve this problem, we explicitly modified our evaluation steps.
- We instructed the LLM judge:
    1. Do not penalize an answer just because it is shorter.
    2. Do not penalize an answer for omitting some points from
       the ideal answer.
    3. Reward semantically correct answers.
    4. Penalize factual contradictions and incorrect claims.

- The main idea is to evaluate factual correctness, not completeness.

9. INTRODUCING RUBRIC TO CONTROL SCORING

- To make our evaluation more consistent and deterministic,
  we introduced the Rubric parameter in G-Eval.
- Instead of allowing the LLM judge to decide the score ranges
  entirely on its own, we explicitly defined how scores should
  be assigned.

- We defined three scoring ranges:

    0–4  : Clear factual errors or contradictions.
    5–8  : Mostly correct, with only minor inaccuracies.
    9–10 : All factual claims are correct.

- This gives the LLM judge clearer instructions about how to
  assign scores.

10. RUNNING THE EVALUATION AGAIN

- After modifying the evaluation steps and adding the rubric,
  we ran the evaluation pipeline again.

- The correctness score improved from 0.66 to 0.84.
- This time:
    - 14 test cases passed.
    - Only 1 test case failed.

- To check whether the evaluation was consistent across runs,
  we executed the evaluation again.
- The score came to approximately 0.83.

- Since the score changed only slightly (0.84 to 0.83),
  this demonstrated that our evaluation results were relatively
  stable across repeated runs.

KEY TAKEAWAY:

By analysing failed test cases, refining evaluation steps and
explicitly defining a scoring rubric, we improved the correctness
evaluation from 0.66 to approximately 0.84 and made its results
more consistent across repeated runs.
"""

"""
11. COMPLETENESS EVALUATION USING G-EVAL

- Completeness is also a judgment-based metric.
- We cannot simply count claims and calculate a ratio to evaluate it.
- We need an LLM judge to compare the generated answer with the
  ideal answer and assign a score.
- However, a simple LLM-as-a-Judge approach can produce varying
  scores across different evaluation runs.
- Therefore, we again use G-Eval to create a custom completeness
  metric, just as we did for correctness.

12. INITIAL COMPLETENESS EVALUATION

- Initially, we ran the completeness evaluation on our 15 test cases.
- The completeness score was 0.68.
- Out of 15 test cases:
    - 5 passed.
    - 10 failed.

- We inspected the failure reasons provided by DeepEval for all
  the failed test cases.
- We identified a problem in our generator prompt.

13. IDENTIFYING THE PROBLEM IN THE GENERATOR PROMPT

- In our original generator prompt, we had instructed the LLM
  to keep its answers clear and concise.
- Because of this instruction, the generator was becoming too
  restrictive while generating answers.
- It was trying to keep answers short and was not covering
  all the important aspects of a question.
- As a result, the generated answers were often correct but
  incomplete.

14. IMPROVING THE GENERATOR PROMPT

- We refined the generator prompt to improve completeness.
- We added the following instructions:

    1. Answer thoroughly.
    2. Identify every distinct part of the question and cover
       each part.
    3. Include all relevant points available in the context.
    4. If a question has multiple parts or a concept has multiple
       components, address all of them instead of stopping
       after answering the first part.
    5. Do not introduce irrelevant information or invent facts.
       The answer must still be grounded in the provided context.

- The objective was to make the answers sufficiently detailed
  without introducing unnecessary information.
- Simply making an answer longer does not guarantee a better
  completeness score. What matters is covering all relevant
  aspects of the question.

15. RUNNING COMPLETENESS EVALUATION AGAIN

- After modifying the generator prompt, we ran the evaluation
  pipeline again.
- The completeness score improved from 0.68 to 0.75.

- This time, out of 15 test cases:
    - 14 passed.
    - Only 1 failed.

- This demonstrated that improving the generator prompt helped
  the RAG application produce more complete answers.

KEY TAKEAWAY:

Use G-Eval to measure completeness, inspect the reasons behind
failed test cases, identify problems in the generator prompt,
and refine the prompt to cover all relevant parts of the question
while remaining grounded in the retrieved context.
"""

"""
16. STYLE EVALUATION USING G-EVAL

- Style is a reference-free metric.
- Unlike correctness and completeness, we do not need an ideal answer
  or a golden answer to evaluate style.
- We simply need to define the desired style using a clear evaluation
  rubric.

- In our case, we wanted the generated answers to follow the CampusX
  teaching style.

- We defined the following characteristics in our rubric:

    1. Explain concepts intuitively using simple language.
    2. Explain the main idea before introducing technical jargon
       or formulas.
    3. Whenever technical terms are used, briefly explain them
       before moving forward.
    4. Use a conversational teaching tone rather than a formal
       textbook-style explanation or generic AI-generated text.
    5. Use examples and analogies wherever they help explain
       abstract concepts.

17. INITIAL STYLE EVALUATION AND IDENTIFYING THE PROBLEM

- Initially, the style score was approximately 0.55.
- The main reason was that our generator prompt did not mention
  anywhere that the answers should follow the CampusX teaching style.
- Therefore, the generator was not producing answers in the
  style we actually wanted.

- Another problem was that our rubric was overemphasising the
  use of examples and analogies.
- The LLM judge was penalizing answers simply because they did
  not contain examples or analogies.

18. REFINING THE STYLE RUBRIC AND GENERATOR PROMPT

- We made two changes:

    1. We modified the generator prompt to explicitly instruct
       the LLM to follow the CampusX teaching style.

    2. We refined the style rubric regarding examples and analogies.

- We clarified that an analogy or concrete example is a bonus
  when explaining an abstract concept.
- If an example makes a difficult concept easier to understand,
  it should be rewarded.
- However, a clear, direct and well-explained answer should
  also receive a good score even if it does not contain an
  example or analogy.
- We should not penalize an answer simply for lacking an example.

19. FINAL STYLE EVALUATION RESULT

- After modifying the generator prompt and refining the rubric,
  we ran the evaluation pipeline again.
- The style score improved from approximately 0.55 to 0.74.

20. CRUX OF G-EVAL

- G-Eval is a custom evaluation approach that improves the
  reliability and consistency of LLM-as-a-Judge evaluations.

- There are several evaluation dimensions such as:
    - Correctness
    - Completeness
    - Style
    - Helpfulness
    - Tonality
    - Safety

- These are judgment-based qualities. Unlike count-based metrics,
  they cannot easily be evaluated by simply counting claims and
  calculating a ratio.

- Even if we ask an LLM judge to directly assign a numerical score
  between 0 and 10, that score can vary significantly across
  different evaluation runs because of the probabilistic nature
  of LLMs.

- G-Eval addresses this problem through two main ideas:
    1. Converting high-level criteria into detailed evaluation
       steps using Chain-of-Thought prompting.
    2. Using probability-weighted scoring instead of simply
       selecting one score token.

- By providing detailed evaluation steps and a scoring rubric,
  we gain more control over how the judge evaluates and assigns
  scores.

- Therefore, G-Eval helps make judgment-based evaluation more
  consistent and deterministic, although it does not eliminate
  all variability.

KEY TAKEAWAY:

G-Eval allows us to build custom evaluation metrics for different
LLM-based applications and makes LLM-as-a-Judge evaluations more
structured, consistent and reliable.
"""