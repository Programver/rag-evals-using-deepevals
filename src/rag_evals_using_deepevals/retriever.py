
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
