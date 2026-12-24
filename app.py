import numpy as np
import os
import logging
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, request, render_template_string, jsonify

from langchain_community.document_loaders import (
    DirectoryLoader,
    TextLoader,
)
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
    raise RuntimeError("GOOGLE_API_KEY is missing.")

app = Flask(__name__)
app.logger.setLevel(logging.INFO)


# --------------------------------------------------
# 2. LOAD COMPANY DOCUMENTS
# --------------------------------------------------

if not DOCUMENTS_PATH.exists():
    raise FileNotFoundError(
        f"Documents folder not found: {DOCUMENTS_PATH}"
    )

loader = DirectoryLoader(
    str(DOCUMENTS_PATH),
    glob="**/*.txt",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"},
)

documents = loader.load()

if not documents:
    raise RuntimeError(
        "No .txt documents were found in the documents folder."
    )

print(
    f"Loaded {len(documents)} document(s).",
    flush=True,
)


# --------------------------------------------------
# 3. SPLIT DOCUMENTS INTO CHUNKS
# --------------------------------------------------

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
)

chunks = text_splitter.split_documents(documents)

if not chunks:
    raise RuntimeError("Document splitting produced no chunks.")

print(
    f"Created {len(chunks)} chunks.",
    flush=True,
)


# --------------------------------------------------
# 4. CREATE GOOGLE EMBEDDINGS
# --------------------------------------------------

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=GOOGLE_API_KEY,
)

print("Google embeddings initialized.", flush=True)


# --------------------------------------------------
# 5. STORE DOCUMENTS IN CHROMADB
# --------------------------------------------------

vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="company_information",
)

print("Documents stored in ChromaDB.", flush=True)


# --------------------------------------------------
# 6. INITIALIZE GEMINI CHAT MODEL
# --------------------------------------------------

chat_model = ChatGoogleGenerativeAI(
    model="gemini-flash-lite-latest",
    temperature=0,
    google_api_key=GOOGLE_API_KEY,
)

print("Gemini chat model initialized.", flush=True)


# --------------------------------------------------
# 7. WEBSITE HTML
# --------------------------------------------------

HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">

    <title>Tech Solutions Lebanon</title>

    <style>
        * {
            box-sizing: border-box;
        }

        body {
            margin: 0;
            padding: 40px 20px;
            font-family: Arial, sans-serif;
            background: #f4f6f9;
            color: #222;
        }

        .container {
            max-width: 700px;
            margin: 50px auto;
            padding: 35px;
            background: white;
            border-radius: 12px;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.08);
        }

        h1 {
            margin-top: 0;
            color: #172554;
            text-align: center;
        }

        .subtitle {
            text-align: center;
            color: #666;
            margin-bottom: 30px;
        }

        label {
            display: block;
            margin-bottom: 10px;
            font-weight: bold;
        }

        textarea {
            width: 100%;
            min-height: 110px;
            padding: 14px;
            border: 1px solid #ccc;
            border-radius: 8px;
            font-size: 16px;
            resize: vertical;
        }

        button {
            width: 100%;
            margin-top: 15px;
            padding: 14px;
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

        button:disabled {
            background: #888;
            cursor: not-allowed;
        }

        .answer {
            margin-top: 25px;
            padding: 20px;
            background: #eff6ff;
            border-left: 4px solid #2563eb;
            border-radius: 8px;
            white-space: pre-wrap;
            line-height: 1.6;
        }

        .error {
            background: #fef2f2;
            border-left-color: #dc2626;
        }

        .hidden {
            display: none;
        }
    </style>
</head>

<body>

    <div class="container">

        <h1>Tech Solutions Lebanon</h1>

        <p class="subtitle">
            Ask us anything about our company and services.
        </p>

        <form method="POST" id="question-form">

            <label for="question">
                Your question
            </label>

            <textarea
                id="question"
                name="question"
                placeholder="Ask your question here..."
                required
            >{{ question }}</textarea>

            <button type="submit" id="submit-button">
                Ask Question
            </button>

        </form>

        {% if answer %}
            <div class="answer">
                <strong>Answer:</strong>
                <p>{{ answer }}</p>
            </div>
        {% endif %}

        {% if error %}
            <div class="answer error">
                {{ error }}
            </div>
        {% endif %}

    </div>

    <script>
        document.getElementById("question-form").addEventListener(
            "submit",
            function () {
                const button = document.getElementById("submit-button");
                button.disabled = true;
                button.textContent = "Processing...";
            }
        );
    </script>

</body>
</html>
"""


# --------------------------------------------------
# 8. EXTRACT GEMINI RESPONSE TEXT
# --------------------------------------------------

def extract_response_text(content):

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts = []

        for item in content:
            if isinstance(item, str):
                text_parts.append(item)

            elif isinstance(item, dict):
                if item.get("type") == "text":
                    text_parts.append(item.get("text", ""))

        return "\n".join(text_parts)

    return str(content)


# --------------------------------------------------
# 9. MAIN WEBSITE ROUTE
# --------------------------------------------------

@app.route("/", methods=["GET", "POST"])
def home():

    question = ""
    answer = ""
    error = ""

    if request.method == "POST":

        question = request.form.get("question", "").strip()

        if not question:
            error = "Please enter a question."

            return render_template_string(
                HTML_PAGE,
                question=question,
                answer=answer,
                error=error,
            )

        try:

            # Generate the question embedding
            print(
                "STEP A: Starting query embedding",
                flush=True,
            )

            query_embedding = embeddings.embed_query(question)

            print(
                "STEP A2: Query embedding generated",
                flush=True,
            )

            # Search ChromaDB directly
            print(
                "STEP B: Starting direct ChromaDB query",
                flush=True,
            )

# Retrieve stored documents and embeddings without using ChromaDB's query()
stored_data = vector_store._collection.get(
    include=["documents", "embeddings"]
)

stored_embeddings = np.asarray(
    stored_data["embeddings"],
    dtype=np.float32
)

query_vector = np.asarray(query_embedding, dtype=np.float32)

# Calculate cosine similarity
denominators = (
    np.linalg.norm(stored_embeddings, axis=1)
    * np.linalg.norm(query_vector)
)

similarities = np.divide(
    stored_embeddings @ query_vector,
    denominators,
    out=np.zeros_like(denominators),
    where=denominators != 0
)

# Select the two most relevant documents
top_indices = np.argsort(similarities)[::-1][:2]

retrieved_documents = [
    stored_data["documents"][int(i)]
    for i in top_indices
    if stored_data["documents"][int(i)]
]

app.logger.info(
    "STEP B2: Manual similarity search completed. Retrieved %s documents.",
    len(retrieved_documents)
)

            print(
                "STEP B2: Direct ChromaDB query completed",
                flush=True,
            )

            documents_found = (
                search_results.get("documents", [[]])[0]
            )

            print(
                f"STEP B3: Retrieved {len(documents_found)} document(s)",
                flush=True,
            )

            # Build context from retrieved documents
            context = "\n\n".join(
                document
                for document in documents_found
                if document
            )

            # Do not invent information
            if not context.strip():

                answer = (
                    "I don't have that information in my "
                    "company knowledge base."
                )

            else:

                # Prepare the prompt
                prompt = f"""
You are the customer support assistant for Tech Solutions Lebanon.

Answer the user's question using ONLY the information in the
COMPANY KNOWLEDGE BASE below.

Rules:
1. Do not invent information.
2. Do not make assumptions.
3. Do not introduce services, prices, policies, or contact details
   that are not explicitly present in the knowledge base.
4. If the answer is not available in the knowledge base, respond
   exactly with:
   I don't have that information in my company knowledge base.
5. Keep your answer clear and concise.

COMPANY KNOWLEDGE BASE:
{context}

USER QUESTION:
{question}

ANSWER:
"""

                # Send prompt to Gemini
                print(
                    "STEP C: Sending question to Gemini",
                    flush=True,
                )

                response = chat_model.invoke(prompt)

                print(
                    "STEP D: Gemini response received",
                    flush=True,
                )

                answer = extract_response_text(response.content)

                if not answer.strip():
                    answer = (
                        "I don't have that information in my "
                        "company knowledge base."
                    )

        except Exception:

            app.logger.exception(
                "ERROR: Failed to process the question."
            )

            error = (
                "Sorry, something went wrong while answering "
                "your question. Please try again."
            )

        return render_template_string(
            HTML_PAGE,
            question=question,
            answer=answer,
            error=error,
        )

    return render_template_string(
        HTML_PAGE,
        question=question,
        answer=answer,
        error=error,
    )


# --------------------------------------------------
# 10. HEALTH CHECK ROUTE
# --------------------------------------------------

@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "status": "ok"
    }), 200


# --------------------------------------------------
# 11. START APPLICATION
# --------------------------------------------------

if __name__ == "__main__":

    port = int(os.environ.get("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False,
    )
