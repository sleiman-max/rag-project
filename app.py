
from pathlib import Path
from flask import Flask, request, render_template_string
from dotenv import load_dotenv

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

app = Flask(__name__)

# 1. Load company documents
DOCUMENTS_PATH = Path("documents")

loader = DirectoryLoader(
    str(DOCUMENTS_PATH),
    glob="**/*.txt",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"}
)

documents = loader.load()

if not documents:
    raise ValueError("No documents found in the documents folder.")

# 2. Split documents into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)

# 3. Create embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 4. Store chunks in ChromaDB
vector_store = Chroma(
    collection_name="company_information",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

vector_store.delete_collection()

vector_store = Chroma(
    collection_name="company_information",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

vector_store.add_documents(chunks)

# 5. Initialize Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-flash-lite-latest",
    temperature=0
)

prompt = ChatPromptTemplate.from_template("""
You are a helpful company assistant.

Answer using ONLY the information below.

If the information is unavailable, say:
"I don't have that information in my knowledge base."

Context:
{context}

Question:
{question}
""")

chain = prompt | llm

# 6. Website interface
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
            max-width: 650px;
            margin: 40px auto;
            background: white;
            padding: 30px;
            border-radius: 12px;
            box-shadow: 0 4px 15px #0001;
        }
        h1 { color: #183153; }
        textarea {
            width: 100%;
            height: 100px;
            padding: 12px;
            box-sizing: border-box;
            font-size: 16px;
        }
        button {
            background: #183153;
            color: white;
            border: 0;
            padding: 13px 25px;
            border-radius: 6px;
            cursor: pointer;
            margin-top: 12px;
        }
        .answer {
            background: #eef3f8;
            padding: 18px;
            border-radius: 8px;
            margin-top: 20px;
            white-space: pre-wrap;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>Tech Solutions Lebanon</h1>
        <p>Ask our AI assistant a question about our company and services.</p>

        <form method="POST">
            <textarea name="question" placeholder="Ask your question..." required>{{ question }}</textarea>
            <br>
            <button type="submit">Ask AI Assistant</button>
        </form>

        {% if answer %}
        <div class="answer">
            <strong>AI Assistant:</strong>
            <p>{{ answer }}</p>
        </div>
        {% endif %}
    </div>
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def home():
    question = ""
    answer = ""

    if request.method == "POST":
        question = request.form.get("question", "").strip()

        if question:
            results = vector_store.similarity_search(question, k=2)

            context = "\n\n".join(
                document.page_content for document in results
            )

            response = chain.invoke({
                "context": context,
                "question": question
            })

            answer = response.text

    return render_template_string(
        HTML,
        question=question,
        answer=answer
    )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
