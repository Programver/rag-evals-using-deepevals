
"""
NOTES: REGEX, DOCUMENT OBJECTS AND TRANSCRIPT LOADING
===================================================

1. REGEX (REGULAR EXPRESSIONS)
------------------------------
- `re` is a built-in Python module used for pattern matching.
- It helps us search, identify, and extract specific patterns from text.
- We don't need to memorise every regex pattern. Just understand
  commonly used patterns.

Common regex patterns:
- \d+     : One or more digits.
- \w+     : One or more letters, digits, or underscores.
- \s+     : One or more whitespace characters.
- .*      : Any character, zero or more times.
- [abc]  : Matches either a, b, or c.

2. re.search()
--------------
- Searches for a particular pattern anywhere in a string.
- Returns a match object if the pattern is found.

Example:
    re.search(r"Session[ _]*(\d+)", "Session_3.vtt").group(1)

Output:
    '3'

Understanding the pattern:
- Session     : Matches the word "Session".
- [ _]*       : Matches zero or more spaces or underscores.
- (\d+)       : Captures one or more digits.
- group(1)    : Extracts the first captured group (session number).

Purpose in our project:
We extract the session number from the transcript filename
so that we know which session each transcript belongs to.

Other useful functions:
- re.findall() : Finds all occurrences of a pattern in a string.


3. LANGCHAIN DOCUMENT OBJECT
----------------------------
Code:
    docs.append(
        Document(
            page_content=text,
            metadata={"session": session}
        )
    )

Explanation:
- Document() creates a LangChain Document object.
- page_content stores the actual transcript text.
- metadata stores additional information about the document.
- Here, metadata stores the session number.
- docs.append() adds this Document object to the docs list.

Example:
    Document(
        page_content="Regression testing checks existing functionality.",
        metadata={"session": "3"}
    )

Why do we do this?
We store each transcript as a LangChain Document along with
its session information.

These Document objects will later be split into smaller chunks
and converted into embeddings for our RAG application.

===================================================
END OF NOTES
===================================================
"""


"""
4. WHITESPACE CHARACTERS
------------------------
Whitespace characters create empty spaces or gaps in text
rather than displaying visible letters or numbers.

Common whitespace characters:

- " "  : Normal space between words.
- \t   : Tab (horizontal indentation).
- \n   : Newline (moves text to the next line).
- \r   : Carriage return.
- \f   : Form feed.
- \v   : Vertical tab.

Example:
    text = "Hello World\nWelcome\tBack"

Here:
- Space separates Hello and World.
- \n moves Welcome to a new line.
- \t adds a tab space.

WHITESPACE IN REGEX:
- \s  : Matches a single whitespace character.
- \s+ : Matches one or more consecutive whitespace characters.

Example:
    re.findall(r"\s+", "Hello   World\nWelcome")

This finds:
- Multiple spaces between Hello and World.
- The newline between World and Welcome.

REMEMBER:
- \d  : Digit.
- \w  : Word character (letter, digit, underscore).
- \s  : Whitespace character.
"""


import os
import re
import glob

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

load_dotenv()  # loads OPENAI_API_KEY from .env

DATA_DIR = "data"
DB_DIR = "chroma_store"


# 1. LOAD ---- read each transcript, throw away the VTT timestamps
def load_transcripts():

    docs = []
    for path in glob.glob(f"{DATA_DIR}/*.vtt"):
        lines = []
        for line in open(path):
            line = line.strip()
            if not line or line == "WEBVTT" or "-->" in line:
                continue
            lines.append(line)
        text = " ".join(lines)

        session = re.search(r"Session[ _]*(\d+)", path).group(1)

        docs.append(Document(page_content=text, metadata={"session": session}))

    return docs


"""
NOTES: load_store() FUNCTION
----------------------------

Purpose:
Builds or loads the Chroma vector database.

1. Initializes the OpenAI embedding model (text-embedding-3-large).

2. Checks whether the Chroma database directory already exists.
   - If yes: Loads the existing database.
   - If no: Proceeds to build a new database.

3. Loads transcripts using load_transcripts().
   Output: A list of LangChain Document objects.

4. Splits documents into smaller chunks using
   RecursiveCharacterTextSplitter.
   - chunk_size = 1000 characters.
   - chunk_overlap = 150 characters.

   Output: A list of smaller Document objects.
   Each contains:
   - page_content: Chunk text.
   - metadata: Session information.

5. Passes the chunks and embedding model to Chroma.from_documents().

6. Chroma converts each chunk into a numerical embedding
   using OpenAI and stores:
   - Embeddings (vectors).
   - Original chunk text.
   - Associated metadata.

7. Persists the database inside the chroma_store directory.

FINAL OUTPUT:
Returns a Chroma vector database object that can be
used later to retrieve relevant document chunks.

"""


# 2. BUILD ---- chunk, embed once, and keep it on disk so we don't re-embed
def load_store():
    embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

    if os.path.exists(DB_DIR):
        return Chroma(persist_directory=DB_DIR, embedding_function=embeddings)

    docs = load_transcripts()

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
    ).split_documents(docs)

    return Chroma.from_documents(chunks, embeddings, persist_directory=DB_DIR)


def build_retriever():
    return load_store().as_retriever(search_kwargs={"k": 5})


# 3. TRY IT ---- python src/retriever.py
if __name__ == "__main__":

    retriever = build_retriever()

    results = retriever.invoke("what is regression testing?")
    
    for r in results:
        print(f"[Session {r.metadata['session']}] {r.page_content[:150]}...\n")



"""
NOTES: RETRIEVER FAILURE MODES AND EVALUATION METRICS
=====================================================

1. POSSIBLE FAILURE MODES OF A RETRIEVER
----------------------------------------

Failure 1: Missing relevant chunks
- The retriever fails to retrieve the correct/relevant chunks
  needed to answer the user's query.

Failure 2: Retrieving irrelevant chunks (Noise)
- The retriever retrieves relevant chunks but also brings
  irrelevant or unwanted chunks along with them.
- These irrelevant chunks introduce noise into the context.

2. RETRIEVER EVALUATION METRICS
--------------------------------

A. PRECISION@K
- Measures how many of the retrieved chunks are relevant.
- K represents the total number of chunks retrieved.

Formula:

    Precision@K = Relevant Retrieved Chunks / K

Example:
- Retriever retrieves 5 chunks.
- Only 3 are relevant.

    Precision@5 = 3/5 = 0.60 (60%)

Higher precision means less irrelevant information (noise).

B. RECALL@K
- Measures how many of all the relevant chunks available
  for a query were successfully retrieved.

Formula:

    Recall@K = Relevant Retrieved Chunks / Total Relevant Chunks

Example:
- There are 10 relevant chunks in the database.
- Retriever successfully retrieves 4 of them.

    Recall@K = 4/10 = 0.40 (40%)

Higher recall means fewer relevant chunks are missed.

3. KEY DIFFERENCE
------------------

Precision: Out of everything retrieved, how much was relevant?

Recall: Out of everything relevant, how much was retrieved?

=====================================================
END OF NOTES
=====================================================
"""


"""
NOTES: RETRIEVER FAILURE MODES AND EVALUATION METRICS
=====================================================

1. POSSIBLE FAILURE MODES OF A RETRIEVER
----------------------------------------

Failure 1: Missing relevant chunks
- The retriever fails to retrieve the correct/relevant chunks
  needed to answer the user's query.

Failure 2: Retrieving irrelevant chunks (Noise)
- The retriever retrieves relevant chunks but also brings
  irrelevant or unwanted chunks along with them.
- These irrelevant chunks introduce noise into the context.

2. RETRIEVER EVALUATION METRICS
--------------------------------

A. PRECISION@K
- Measures how many of the retrieved chunks are relevant.
- K represents the total number of chunks retrieved.

Formula:

    Precision@K = Relevant Retrieved Chunks / K

Example:
- Retriever retrieves 5 chunks.
- Only 3 are relevant.

    Precision@5 = 3/5 = 0.60 (60%)

Higher precision means less irrelevant information (noise).

B. RECALL@K
- Measures how many of all the relevant chunks available
  for a query were successfully retrieved.

Formula:

    Recall@K = Relevant Retrieved Chunks / Total Relevant Chunks

Example:
- There are 10 relevant chunks in the database.
- Retriever successfully retrieves 4 of them.

    Recall@K = 4/10 = 0.40 (40%)

Higher recall means fewer relevant chunks are missed.

3. KEY DIFFERENCE
------------------

Precision: Out of everything retrieved, how much was relevant?

Recall: Out of everything relevant, how much was retrieved?

=====================================================
END OF NOTES
=====================================================
"""


"""
5. ENGINEERING CHALLENGES OF PRECISION AND RECALL
   EVALUATION IN PRODUCTION RAG APPLICATIONS
--------------------------------------------------

The main challenge is the creation and maintenance of
the Golden Dataset.

A. MANUAL CREATION OF THE GOLDEN DATASET

Suppose:
- We have 800 document chunks.
- We have 50 evaluation questions.
- For each question, we manually identify the chunk numbers
  containing the relevant answers.

Problem:
- A person has to manually examine the 800 chunks for
  every question to identify the relevant chunks.
- This is extremely tedious and time-consuming.
- Creating a reliable Golden Dataset requires significant
  manual effort.

B. DOCUMENT UPDATES MAKE THE GOLDEN DATASET OUTDATED

Suppose our original documents change or new documents
are added.

Problems:
- We may need to rebuild the vector database.
- Chunk boundaries and chunk numbers may change.
- The answers to existing questions may now exist in
  different chunks.
- Therefore, the old Golden Dataset may no longer be valid.

We may have to manually identify the relevant chunks
and recreate the Golden Dataset again.

C. CHANGING THE CHUNKING STRATEGY

Suppose:
- Our current Recall@K = 0.65.
- We are not satisfied with this performance.
- We want to experiment with different chunking strategies.

Possible changes:
- Increase or decrease chunk_size.
- Increase or decrease chunk_overlap.

Problem:
- Changing the chunking strategy changes the boundaries
  and content of individual chunks.
- Therefore, the existing vector database must be rebuilt.
- The previous Golden Dataset, which refers to old chunk
  numbers, may no longer be valid.
- We must manually identify the relevant chunks again
  and recreate the Golden Dataset.

This makes experimentation extremely expensive.

D. WHY IS THIS NOT A GOOD PRODUCTION-LEVEL SOLUTION?

Repeatedly creating Golden Datasets manually whenever:
- Documents change.
- New documents are added.
- Chunking strategies change.

is not a scalable engineering solution.

It requires excessive manual effort and makes continuous
evaluation difficult.

CONCLUSION:
Although manually created Golden Datasets can work in
small or controlled experiments, this approach becomes
difficult to maintain at production scale.

Production RAG systems need more scalable and maintainable
evaluation approaches.

=====================================================
END OF NOTES
=====================================================
"""

"""
6. SOLUTION: CONTEXTUAL RECALL (DeepEval)
-----------------------------------------

PROBLEM WITH THE OLD APPROACH:
- Traditional Recall@K requires storing the relevant chunk
  numbers for every question in the Golden Dataset.
- Changing the chunking strategy changes chunk boundaries
  and chunk numbers.
- Therefore, the Golden Dataset needs to be recreated.

NEW APPROACH: STORE IDEAL ANSWERS INSTEAD OF CHUNK NUMBERS.

Step 1: CREATE THE GOLDEN DATASET
- Store the ideal answer for each evaluation question.
- Construct answers using the original documents.
- Write answers in a way that allows an LLM to break them
  into smaller, independent factual claims.

Step 2: RETRIEVE CHUNKS
- Pass a question to the retriever.
- The retriever searches the vector database.
- It returns the top K relevant chunks.

Step 3: BREAK THE IDEAL ANSWER INTO CLAIMS
- Use an LLM to break the ideal answer into individual claims.
- Each claim represents an important piece of information
  required to answer the question.

Step 4: CHECK WHETHER EACH CLAIM IS SUPPORTED
- For every claim, check whether the retrieved chunks
  contain information supporting that claim.
- An LLM acts as a judge to perform this comparison.

Step 5: COMPUTE CONTEXTUAL RECALL

Formula:

Contextual Recall =
Number of supported claims /
Total number of claims in the ideal answer

EXAMPLE:

Question: What is regression testing?

Suppose the ideal answer contains three claims:

Claim 1: Regression testing checks whether new changes
         break existing functionality.

Claim 2: It is performed after modifying the software.

Claim 3: It ensures previously working features continue
         to function correctly.

Now suppose the retriever returns five chunks.

The LLM judge checks whether those five chunks collectively
provide support for each of the three claims.

Suppose:
- Claim 1: Supported.
- Claim 2: Supported.
- Claim 3: Not supported.

Therefore:

Contextual Recall = 2/3 = 0.67 (67%)

WHY IS THIS APPROACH BETTER?

Suppose we change our chunking strategy:
- Change chunk_size.
- Change chunk_overlap.

The chunk boundaries and chunk numbers will change,
but the ideal answer to our evaluation question remains
the same.

Therefore:
- We do not need to recreate the Golden Dataset.
- We simply retrieve the new chunks.
- The LLM judge checks whether those chunks support
  the existing ideal answer's claims.

KEY DIFFERENCE:

Traditional Recall@K:
Stores relevant chunk numbers in the Golden Dataset.

Contextual Recall:
Stores ideal answers and evaluates whether the retrieved
context supports the claims in those answers.

MAIN ADVANTAGE:
The Golden Dataset becomes independent of chunk boundaries,
making experimentation with different chunking strategies
much easier.

=====================================================
END OF NOTES
=====================================================
"""


"""
7. CONTEXTUAL PRECISION (DeepEval)
-----------------------------------

1. GOLDEN DATASET CREATION
--------------------------
- Same approach as Contextual Recall.
- Store the question and its ideal answer.
- The ideal answer is constructed using the knowledge base.
- We do not store relevant chunk numbers.

2. RETRIEVAL
------------
- The retriever receives the user's question.
- It retrieves the top K chunks (e.g., 5 chunks).

3. EVALUATING EACH RETRIEVED CHUNK
-----------------------------------
- An LLM judge evaluates each retrieved chunk.
- It checks whether the chunk is relevant and helpful
  in answering the user's question.
- Each chunk is classified as relevant (1) or irrelevant (0).

4. RANK-AWARE PRECISION
-----------------------
DeepEval uses Contextual Precision, which is rank-aware.

This means:
- It considers whether retrieved chunks are relevant.
- It also considers the ORDER in which they are retrieved.
- Relevant chunks appearing higher in the ranking receive
  more credit than relevant chunks appearing lower.

EXAMPLE:

Suppose two retrievers return 5 chunks each.

CASE A: Relevant chunks appear at the top.

Ranking:       1    2    3    4    5
Relevance:     1    1    0    0    0

Stepwise Precision:
               1/1, 2/2, 2/3, 2/4, 2/5

Average Precision:
               (1 + 1 + 0.67 + 0.50 + 0.40) / 5

               = 0.714

CASE B: Relevant chunks appear at the bottom.

Ranking:       1    2    3    4    5
Relevance:     0    0    0    1    1

Stepwise Precision:
               0/1, 0/2, 0/3, 1/4, 2/5

Average Precision:
               (0 + 0 + 0 + 0.25 + 0.40) / 5

               = 0.13

5. CONCLUSION
-------------
- Case A receives a higher score than Case B.
- Both retrievers retrieved exactly two relevant chunks.
- However, Case A ranked the relevant chunks higher.

Therefore, Contextual Precision rewards retrievers that
place relevant chunks higher in their retrieval ranking.

KEY DIFFERENCE:

Contextual Recall:
Checks whether the retrieved context contains the
information needed to answer the question.

Contextual Precision:
Checks whether the retrieved chunks are relevant and
whether the relevant chunks appear higher in the ranking.

=====================================================
END OF NOTES
=====================================================
"""
