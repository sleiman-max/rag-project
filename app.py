
import os
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, render_template_string, request
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_chroma import Chroma
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ==========================================
# 1. ENVIRONMENT VARIABLES
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise RuntimeError(
        "GOOGLE_API_KEY is missing. Add it to your .env file "
        "or to your Render environment variables."
    )


# ==========================================
# 2. FLASK CONFIGURATION
# ==========================================

app = Flask(__name__)

DOCUMENTS_PATH = BASE_DIR / "documents"

COLLECTION_NAME = "company_information"

FALLBACK_ANSWER = (
    "I don't have that information in my company knowledge base."
)


# ==========================================
# 3. LOAD KNOWLEDGE-BASE DOCUMENTS
# ==========================================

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

print(f"Loaded {len(documents)} document(s).", flush=True)


# ==========================================
# 4. SPLIT DOCUMENTS INTO CHUNKS
# ==========================================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
)

chunks = text_splitter.split_documents(documents)

if not chunks:
    raise RuntimeError(
        "No text chunks were created from the documents."
    )

print(f"Created {len(chunks)} chunks.", flush=True)


# ==========================================
# 5. CREATE GOOGLE EMBEDDINGS
# ==========================================

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=GOOGLE_API_KEY,
)


# ==========================================
# 6. STORE DOCUMENTS IN CHROMADB
# ==========================================

vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name=COLLECTION_NAME,
)

print("Documents stored in ChromaDB.", flush=True)


# ==========================================
# 7. INITIALIZE GEMINI CHAT MODEL
# ==========================================

chat_model = ChatGoogleGenerativeAI(
    model="gemini-flash-lite-latest",
    temperature=0,
    google_api_key=GOOGLE_API_KEY,
)


# ==========================================
# 8. WEBSITE HTML
# ==========================================

HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">

<head>
    <meta charset="UTF-8">

    <meta
        name="viewport"
        content="width=device-width, initial-scale=1.0"
    >

    <title>Tech Solutions Lebanon - AI Assistant</title>

    <style>

        * {
            box-sizing: border-box;
        }

        body {
            margin: 0;
            padding: 40px 16px;
            font-family: Arial, sans-serif;
            background: #f3f4f6;
            color: #1f2937;
        }

        .container {
            max-width: 720px;
            margin: 0 auto;
            padding: 32px;
            background: white;
            border-radius: 12px;
            box-shadow: 0 4px 18px rgba(0, 0, 0, 0.08);
        }

        h1 {
            margin-top: 0;
            color: #111827;
        }

        .subtitle {
            color: #6b7280;
        }

        label {
            display: block;
            margin: 24px 0 8px;
            font-weight: bold;
        }

        input {
            width: 100%;
            padding: 14px;
            border: 1px solid #d1d5db;
            border-radius: 8px;
            font-size: 16px;
        }

        button {
            margin-top: 14px;
            padding: 12px 20px;
            border: none;
            border-radius: 8px;
            background: #2563eb;
            color: white;
            font-size: 16px;
            cursor: pointer;
        }

        button:hover {
            background: #1d4ed8;
        }

        .answer {
            margin-top: 24px;
            padding: 18px;
            border-radius: 8px;
            background: #eff6ff;
            white-space: pre-wrap;
            line-height: 1.6;
        }

    </style>

</head>

<body>

    <main class="container">

        <h1>Tech Solutions Lebanon</h1>

        <p class="subtitle">
            Ask our AI assistant about our services and pricing.
        </p>

        <form method="POST" action="/">

            <label for="question">
                Your question
            </label>

            <input
                type="text"
                id="question"
                name="question"
                placeholder="Ask us something..."
                value="{{ question }}"
                required
            >

            <button type="submit">
                Send
            </button>

        </form>

        {% if answer %}

            <section class="answer">

                <strong>Answer:</strong>

                <p>{{ answer }}</p>

            </section>

        {% endif %}

    </main>

</body>

</html>
"""


# ==========================================
# 9. MAIN FLASK ROUTE
# ==========================================

@app.route("/", methods=["GET", "POST"])
def home():

    question = ""
    answer = ""

    if request.method == "POST":

        question = request.form.get(
            "question", ""
        ).strip()

        if question:

            try:

                # STEP A: Generate query embedding

                print(
                    "STEP A: Starting query embedding",
                    flush=True
                )

                query_embedding = embeddings.embed_query(
                    question
                )

                print(
                    "STEP A2: Query embedding generated",
                    flush=True
                )


                # STEP B: Retrieve relevant document chunks

                results = vector_store.similarity_search_by_vector(
                    query_embedding,
                    k=2,
                )

                print(
                    "STEP B: Similarity search completed",
                    flush=True
                )


                # STEP C: Build context and prompt

                context = "\n\n".join(
                    document.page_content
                    for document in results
                )

                if not context.strip():

                    answer = FALLBACK_ANSWER

                else:

                    prompt = f"""
You are the customer support assistant
for Tech Solutions Lebanon.

Answer the customer's question using ONLY
the information in the COMPANY KNOWLEDGE BASE below.

RULES:

- Do not invent information.
- Do not assume prices, services, policies,
  or contact details.
- Only use information explicitly supported
  by the knowledge base.
- If the answer is not available, reply exactly:

"I don't have that information in my company knowledge base."

- Keep your answer clear, polite, and concise.

COMPANY KNOWLEDGE BASE:

{context}

CUSTOMER QUESTION:

{question}

ANSWER:
"""

                    # STEP D: Generate Gemini response

                    print(
                        "STEP C: Sending question to Gemini",
                        flush=True
                    )

                    response = chat_model.invoke(prompt)

                    print(
                        "STEP D: Gemini response received",
                        flush=True
                    )

                    content = response.content

                    if isinstance(content, str):

                        answer = content.strip()

                    elif isinstance(content, list):

                        answer = "\n".join(
                            item.get("text", "")
                            if isinstance(item, dict)
                            else str(item)
                            for item in content
                        ).strip()

                    else:

                        answer = str(content).strip()


            except Exception:

                app.logger.exception(
                    "Error while processing the question."
                )

                answer = (
                    "Sorry, something went wrong while "
                    "answering your question. Please try again."
                )


    return render_template_string(
        HTML_PAGE,
        question=question,
        answer=answer,
    )


# ==========================================
# 10. HEALTH CHECK ROUTE
# ==========================================

@app.route("/health", methods=["GET"])
def health():

    return {"status": "ok"}, 200


# ==========================================
# 11. START FLASK SERVER
# ==========================================

if __name__ == "__main__":

    port = int(os.environ.get("PORT", "5000"))

    app.run(
        host="0.0.0.0",
        port=port,
    )
