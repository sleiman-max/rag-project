
import os
import logging
import math
from pathlib import Path

from flask import Flask, request, render_template_string
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI,
)
from langchain_chroma import Chroma


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DOCUMENTS_PATH = BASE_DIR / "documents"

load_dotenv(BASE_DIR / ".env")

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY is missing.")

app = Flask(__name__)
import time
from flask import g

@app.before_request
def log_request_start():
    g.request_start_time = time.perf_counter()
    app.logger.info(
        "REQUEST START: %s %s",
        request.method,
        request.path
    )

@app.after_request
def log_request_end(response):
    start_time = getattr(g, "request_start_time", None)

    if start_time is not None:
        duration = time.perf_counter() - start_time

        app.logger.info(
            "REQUEST END: %s %s | Status: %s | Duration: %.3fs",
            request.method,
            request.path,
            response.status_code,
            duration
        )

    return response
logging.basicConfig(level=logging.INFO)


# --------------------------------------------------
# 2. LOAD DOCUMENTS
# --------------------------------------------------

documents = []

if DOCUMENTS_PATH.exists():
    for file_path in DOCUMENTS_PATH.rglob("*.txt"):
        try:
            content = file_path.read_text(encoding="utf-8")

            if content.strip():
                documents.append(
                    Document(
                        page_content=content,
                        metadata={"source": str(file_path)}
                    )
                )

        except Exception:
            app.logger.exception(
                "Failed to load document: %s", file_path
            )

if not documents:
    raise ValueError("No text documents found in the documents folder.")

app.logger.info("Loaded %s document(s).", len(documents))


# --------------------------------------------------
# 3. SPLIT DOCUMENTS INTO CHUNKS
# --------------------------------------------------

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)

if not chunks:
    raise ValueError("Document splitting produced no chunks.")

app.logger.info("Created %s chunks.", len(chunks))


# --------------------------------------------------
# 4. INITIALIZE GOOGLE EMBEDDINGS
# --------------------------------------------------

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=GOOGLE_API_KEY
)

app.logger.info("Google embeddings initialized.")


# --------------------------------------------------
# 5. STORE DOCUMENTS IN CHROMADB
# --------------------------------------------------

vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="company_information"
)

app.logger.info("Documents stored in ChromaDB.")


# --------------------------------------------------
# 6. CACHE DOCUMENT EMBEDDINGS IN MEMORY
# --------------------------------------------------

app.logger.info("Creating in-memory document embedding cache.")

chunk_texts = [
    chunk.page_content for chunk in chunks
]

document_embeddings = embeddings.embed_documents(chunk_texts)

if len(document_embeddings) != len(chunk_texts):
    raise ValueError("Document embedding count does not match chunk count.")

app.logger.info(
    "In-memory cache ready with %s document embeddings.",
    len(document_embeddings)
)


# --------------------------------------------------
# 7. INITIALIZE GEMINI CHAT MODEL
# --------------------------------------------------

llm = ChatGoogleGenerativeAI(
    model="gemini-flash-lite-latest",
    temperature=0,
    google_api_key=GOOGLE_API_KEY
)

app.logger.info("Gemini chat model initialized.")


# --------------------------------------------------
# 8. HTML PAGE
# --------------------------------------------------

HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>Tech Solutions Lebanon - AI Assistant</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">

    <style>
        body {
            font-family: Arial, sans-serif;
            background: #f3f4f6;
            margin: 0;
            padding: 30px 15px;
        }

        .container {
            max-width: 750px;
            margin: 40px auto;
            background: white;
            padding: 30px;
            border-radius: 12px;
            box-shadow: 0 3px 15px rgba(0,0,0,0.08);
        }

        h1 {
            color: #172554;
            text-align: center;
        }

        .description {
            text-align: center;
            color: #666;
            margin-bottom: 25px;
        }

        textarea {
            width: 100%;
            box-sizing: border-box;
            min-height: 110px;
            padding: 14px;
            border: 1px solid #ccc;
            border-radius: 8px;
            font-size: 16px;
            resize: vertical;
        }

        button {
            width: 100%;
            padding: 14px;
            margin-top: 12px;
            background: #2563eb;
            color: white;
            border: none;
            border-radius: 8px;
            font-size: 16px;
            cursor: pointer;
        }

        button:hover {
            background: #1d4ed8;
        }

        .answer {
            margin-top: 25px;
            padding: 20px;
            background: #eff6ff;
            border-radius: 8px;
            line-height: 1.6;
            white-space: pre-wrap;
        }

        .error {
            background: #fef2f2;
            color: #991b1b;
        }
    </style>
</head>

<body>
    <div class="container">

        <h1>Tech Solutions Lebanon</h1>

        <p class="description">
            Ask our AI assistant a question about our company and services.
        </p>

        <form method="POST">

            <textarea
                name="question"
                placeholder="Ask your question here..."
                required
            >{{ question }}</textarea>

            <button type="submit">Ask AI Assistant</button>

        </form>

        {% if answer %}
            <div class="answer {% if error %}error{% endif %}">
                <strong>
                    {% if error %}Error:{% else %}Answer:{% endif %}
                </strong>

                <p>{{ answer }}</p>
            </div>
        {% endif %}

    </div>
</body>
</html>
"""


# --------------------------------------------------
# 9. COSINE SIMILARITY
# --------------------------------------------------

def cosine_similarity(vector_a, vector_b):

    dot_product = sum(
        float(a) * float(b)
        for a, b in zip(vector_a, vector_b)
    )

    magnitude_a = math.sqrt(
        sum(float(a) ** 2 for a in vector_a)
    )

    magnitude_b = math.sqrt(
        sum(float(b) ** 2 for b in vector_b)
    )

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return dot_product / (magnitude_a * magnitude_b)


# --------------------------------------------------
# 10. MAIN QUESTION ROUTE
# --------------------------------------------------

@app.route("/", methods=["GET", "POST"])
def home():

    question = ""
    answer = ""
    error = False

    if request.method == "POST":

        question = request.form.get("question", "").strip()

        if not question:
            answer = "Please enter a question."
            error = True

            return render_template_string(
                HTML_PAGE,
                question=question,
                answer=answer,
                error=error
            )

        try:

            # STEP A: Embed the user's question

            app.logger.info("STEP A: Starting query embedding")

            query_embedding = embeddings.embed_query(question)

            app.logger.info("STEP A2: Query embedding generated")

            # STEP B: Compare against cached document embeddings
            # No ChromaDB retrieval call is made here.

            app.logger.info(
                "STEP B: Comparing against %s cached embeddings",
                len(document_embeddings)
            )

            scored_documents = []

            for index, stored_embedding in enumerate(document_embeddings):

                similarity = cosine_similarity(
                    query_embedding,
                    stored_embedding
                )

                scored_documents.append(
                    (similarity, chunk_texts[index])
                )

            # STEP C: Select the two most relevant chunks

            scored_documents.sort(
                key=lambda item: item[0],
                reverse=True
            )

            top_documents = scored_documents[:2]

            retrieved_documents = [
                document
                for similarity, document in top_documents
                if document
            ]

            app.logger.info(
                "STEP C: Selected %s relevant chunks",
                len(retrieved_documents)
            )

            # STEP D: Build context

            if not retrieved_documents:

                context = (
                    "I don't have that information "
                    "in my company knowledge base."
                )

            else:

                context = "\n\n".join(retrieved_documents)

            # STEP E: Ask Gemini

            app.logger.info("STEP D: Sending question to Gemini")

            prompt = f"""
You are the official AI assistant for Tech Solutions Lebanon.

Answer the user's question using ONLY the company knowledge base
provided below.

STRICT RULES:

1. Never invent company information.
2. Never invent prices, services, policies, or contact details.
3. If the answer is not present in the knowledge base, respond EXACTLY:

I don't have that information in my company knowledge base.

4. Keep answers clear and concise.
5. Do not use outside knowledge to answer company questions.

COMPANY KNOWLEDGE BASE:

{context}

USER QUESTION:

{question}

ANSWER:
"""

            response = llm.invoke(prompt)

            # STEP F: Extract Gemini response

            answer_content = response.content

            if isinstance(answer_content, str):

                answer = answer_content

            elif isinstance(answer_content, list):

                answer_parts = []

                for item in answer_content:

                    if isinstance(item, dict):
                        text_part = item.get("text")

                        if text_part:
                            answer_parts.append(text_part)

                    elif isinstance(item, str):
                        answer_parts.append(item)

                answer = "\n".join(answer_parts)

            else:

                answer = str(answer_content)

            if not answer.strip():
                raise ValueError("Gemini returned an empty response.")

            app.logger.info(
                "STEP E: Gemini response received successfully"
            )

        except Exception:

            app.logger.exception(
                "ERROR: Failed to process the question."
            )

            answer = (
                "An error occurred while processing your question. "
                "Please try again."
            )

            error = True

    return render_template_string(
        HTML_PAGE,
        question=question,
        answer=answer,
        error=error
    )


# --------------------------------------------------
# 11. HEALTH CHECK
# --------------------------------------------------

@app.route("/health", methods=["GET"])
def health():

    return {
        "status": "ok",
        "message": "RAG application is running."
    }, 200


# --------------------------------------------------
# 12. START APPLICATION
# --------------------------------------------------

if __name__ == "__main__":

    port = int(os.environ.get("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )
