from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# faithfulness-first prompt: ground every claim in the context, abstain if unsure
prompt = ChatPromptTemplate.from_template(
    """You are a helpful teaching assistant for a course on LLM evaluations.
Answer the student's question using ONLY the context provided below.

Rules:
- Use ONLY information present in the context. Do not add outside knowledge.
- Do not strengthen or overstate claims. If the context says two things are
  "different," do not upgrade that to "separate methods" or stronger wording.
- The context is an informal lecture transcript. Synthesize and rephrase what
  IS there — do not require the question's exact wording to appear.
- Only abstain if the context contains NOTHING relevant to the question. If it
  contains partial information, answer with what is present.
- If you must abstain, say exactly:
  "I don't have enough information in the course material to answer that."
- Answer the question DIRECTLY in the first sentence. Keep supporting detail
  tight — include at most one or two examples, and only if they serve the
  question being asked.

Context:
{context}

Question: {question}

Answer:"""
)


chain = prompt | llm | StrOutputParser()


def generate(query: str, context: list[str]) -> str:
    """Generate a grounded answer from the query and context chunks."""
    context_text = "\n\n".join(context)
    return chain.invoke({"question": query, "context": context_text})


# quick manual test: python src/generator.py
if __name__ == "__main__":
    ctx = [
        "Online eval means evaluating your system on live production traffic "
        "after deployment. It works without an answer key, unlike offline eval."
    ]
    print(generate("what is online eval?", ctx))


"""
NOTES: GENERATOR COMPONENT AND ITS EVALUATION
==============================================

1. GENERATOR COMPONENT
-----------------------
- The generator receives the user's question and the
  retrieved context chunks from the retriever.
- It uses an LLM to generate an answer based on the
  provided context.

In this implementation:
- ChatOpenAI initializes the LLM.
- ChatPromptTemplate defines the instructions for the LLM.
- StrOutputParser extracts the final text response.
- The chain connects these components:

      Prompt -> LLM -> Output Parser

2. EVALUATION METRICS FOR THE GENERATOR
----------------------------------------

A. FAITHFULNESS
- Checks whether the generated answer is grounded in
  the retrieved context.
- Ensures the LLM does not introduce unsupported claims
  using its external or pretrained knowledge.

B. ANSWER RELEVANCY
- Checks whether the generated answer actually addresses
  the user's question.
- An answer might be grounded in the retrieved context
  but still fail to address what the user specifically asked.

IMPORTANT:
An answer can be faithful but irrelevant.
For example, the LLM might correctly state something
from the retrieved context, but that information may
not answer the user's question.

3. APPLICATION-LEVEL EVALUATION
--------------------------------
Other generator-related evaluation aspects include:

- Citation Accuracy
- Completeness
- Correctness

These will be discussed later when we evaluate the
complete RAG application at the application level.

CURRENT SCOPE:
For now, our focus is on evaluating the generator using
Faithfulness and Answer Relevancy.

==============================================
END OF NOTES
==============================================
"""



"""
4. EVALUATING THE GENERATOR IN ISOLATION
-----------------------------------------

Since we are evaluating the Generator independently,
the Retriever is NOT connected to it.

Therefore:
- We manually prepare our Golden Dataset.
- It contains questions and their corresponding ideal answers.
- These ideal answers act as reference material during
  evaluation.

A. FAITHFULNESS (REFERENCE-BASED)
---------------------------------
Purpose:
Checks whether the generated answer is supported by
the ideal answer stored in our Golden Dataset.

Evaluation process:
1. Take the generated answer.
2. Use an LLM judge to break it into individual claims.
3. Check whether each claim is supported by the ideal answer.
4. Calculate the proportion of supported claims.

Example:
- Generated answer is broken into 5 claims.
- 3 claims are supported by the ideal answer.

    Faithfulness = 3/5 = 0.60 (60%)

B. ANSWER RELEVANCY (REFERENCE-FREE)
-------------------------------------
Purpose:
Checks whether the generated answer actually addresses
the user's question.

Evaluation process:
1. Take the user's question and generated answer.
2. Use an LLM judge to break the generated answer into claims.
3. Check whether each claim helps answer the user's question.
4. Evaluate how relevant the generated answer is to the query.

IMPORTANT:
- Answer Relevancy does NOT require a Golden Dataset
  or an ideal/reference answer.
- It is a reference-free metric.
- Only the user's question and generated answer are needed.

WHY USE AN LLM AS A JUDGE?
--------------------------
A strong LLM acts as an evaluator to:
- Identify individual claims in the generated answer.
- Compare claims against the appropriate reference.
- Judge whether claims are supported or relevant.

KEY DIFFERENCE:
- Faithfulness: Is the generated answer supported by
  the ideal answer?
- Answer Relevancy: Does the generated answer address
  the user's question?

CURRENT SETUP:
We evaluate the Generator in isolation using a manually
prepared Golden Dataset, without connecting the Retriever.

==============================================
END OF NOTES
==============================================
"""
