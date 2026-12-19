
import os
import shutil
from pathlib import Path

from flask import Flask, request, render_template_string
from dotenv import load_dotenv

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI,
)

# Load environment variables
load_dotenv()

# Initialize Flask
app = Flask(__name__)

# Configuration
DOCUMENTS_PATH = Path("documents")
CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "company_information"

# Check API key
if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError("GOOGLE_API_KEY is missing.")

# 1. Load company documents
loader = DirectoryLoader(
    str(DOCUMENTS_PATH),
    glob="**/*.txt",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"}
)

documents = loader.load()

if not documents:
    raise ValueError("No documents found in the documents folder.")

print(f"Loaded {len(documents)} document(s).")

# 2. Split documents into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)

print(f"Created {len(chunks)} chunks.")

# 3. Create Google embeddings
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)

# 4. Create Chroma vector database
if Path(CHROMA_PATH).exists():
    shutil.rmtree(CHROMA_PATH)

vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name=COLLECTION_NAME,
    persist_directory=CHROMA_PATH
)

print("Documents stored in ChromaDB.")

# 5. Initialize Gemini chat model
llm = ChatGoogleGenerativeAI(
    model="gemini-flash-lite-latest",
    temperature=0
)

# 6. Website HTML
HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Tech Solutions Lebanon AI Assistant</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">

    <style>
        body {
            font-family: Arial, sans-serif;
            background: #f4f6f8;
            margin: 0;
            padding: 30px 15px;
        }

        .container {
            max-width: 700px;
            margin: auto;
            background: white;
            padding: 25px;
            border-radius: 12px;
            box-shadow: 0 2px 12px rgba(0,0,0,0.08);
        }

        h1 {
            color: #222;
            text-align: center;
        }

        p {
            color: #666;
            text-align: center;
        }

        textarea {
            width: 100%;
            box-sizing: border-box;
            padding: 12px;
            border: 1px solid #ccc;
            border-radius: 8px;
            font-size: 16px;
            resize: vertical;
        }

        button {
            width: 100%;
            margin-top: 12px;
            padding: 13px;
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
            padding: 18px;
            background: #f0f4ff;
            border-radius: 8px;
            white-space: pre-wrap;
            line-height: 1.6;
        }
    </style>
</head>

<body>
    <div class="container">
        <h1>Tech Solutions Lebanon</h1>
        <p>Ask our AI assistant about our services and pricing.</p>

        <form method="POST">
            <textarea
                name="question"
                rows="4"
                placeholder="Ask your question..."
                required
            >{{ question }}</textarea>

            <button type="submit">Ask AI Assistant</button>
        </form>

        {% if answer %}
        <div class="answer">
            <strong>AI Assistant:</strong>
            <br><br>
            {{ answer }}
        </div>
        {% endif %}
    </div>
</body>
</html>
"""

# 7. Website route
@app.route("/", methods=["GET", "POST"])
def home():

    question = ""
    answer = ""

    if request.method == "POST":

        question = request.form.get("question", "").strip()

        if question:

            try:
                # Retrieve relevant document chunks
               print("STEP A: Starting query embedding", flush=True)

query_embedding = embeddings.embed_query(question)

print("STEP A2: Query embedding generated", flush=True)

results = vector_store.similarity_search_by_vector(
    query_embedding,
    k=2
)

print("STEP B: Similarity search completed", flush=True)

                context = "\n\n".join(
                    document.page_content
                    for document in results
                )

                # Create prompt
                prompt = f"""
You are the customer support assistant for Tech Solutions Lebanon.

Answer using ONLY the information in the company context.

If the answer is unavailable, say:
"I don't have that information in my company knowledge base."

Do not invent prices, services, policies, or contact information.

Company context:
{context}

Customer question:
{question}

Answer:
"""

                # Generate answer
                print("STEP C: Sending prompt to Gemini", flush=True)
                response = llm.invoke(prompt)
                print("STEP D: Gemini responded", flush=True)
                content = response.content

                # Convert response into clean text
                if isinstance(content, str):
                    answer = content

                elif isinstance(content, list):
                    text_parts = []

                    for item in content:
                        if isinstance(item, dict) and item.get("type") == "text":
                            text_parts.append(item.get("text", ""))
                        elif isinstance(item, str):
                            text_parts.append(item)

                    answer = "\n".join(text_parts).strip()

                else:
                    answer = str(content)

            except Exception as e:
                print(f"Error: {e}")
                answer = "Sorry, something went wrong. Please try again."

    return render_template_string(
        HTML,
        question=question,
        answer=answer
    )


# 8. Start application
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
