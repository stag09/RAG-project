from fastapi import FastAPI, UploadFile, File, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PyPDF2 import PdfReader
from docx import Document
from dotenv import load_dotenv
import cohere
import numpy as np
import os
import logging

# Load environment variables
load_dotenv()

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI()

# Load Cohere API key correctly
api_key = os.getenv("CO_API_KEY")
if not api_key:
    raise ValueError("CO_API_KEY not found in environment variables.")

co = cohere.Client(api_key)

# Mount static files and templates
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Initialize state
app.state.chunks = []
app.state.embeddings = []

# Text extraction function
def extract_text(file: UploadFile):
    if file.filename.endswith(".pdf"):
        reader = PdfReader(file.file)
        return "\n".join(page.extract_text() for page in reader.pages if page.extract_text())
    elif file.filename.endswith(".docx"):
        doc = Document(file.file)
        return "\n".join(p.text for p in doc.paragraphs)
    elif file.filename.endswith(".txt"):
        return file.file.read().decode("utf-8")
    else:
        return ""

# Chunking function
def chunk_text(text, size=3000, overlap=100):
    return [text[i:i+size] for i in range(0, len(text), size - overlap)]

# Home route
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

# Upload route
@app.post("/upload/")
async def upload(file: UploadFile = File(...)):
    try:
        logger.info(f"Received file: {file.filename}")
        text = extract_text(file)
        logger.info(f"Extracted text length: {len(text)}")
        app.state.chunks = chunk_text(text)
        logger.info(f"Generated {len(app.state.chunks)} chunks")

        # Embed chunks
        app.state.embeddings = co.embed(
            texts=app.state.chunks,
            model="embed-english-v3.0",
            input_type="search_document"
        ).embeddings

        logger.info("Embeddings created")
        return {"message": f"{len(app.state.chunks)} chunks embedded"}
    except Exception as e:
        logger.error(f"Upload error: {e}")
        return {"message": "Failed to process document."}

# Ask route
@app.post("/ask/")
async def ask(query: str = Form(...)):
    if not app.state.chunks or not app.state.embeddings:
        return {"error": "No document uploaded yet."}
    
    query_embedding = co.embed(
        texts=[query],
        model="embed-english-v3.0",
        input_type="search_query"
    ).embeddings[0]

    scores = [np.dot(query_embedding, np.array(e)) for e in app.state.embeddings]
    best_chunk = app.state.chunks[int(np.argmax(scores))]

    prompt = f"Answer the question based on the context:\n\nContext:\n{best_chunk}\n\nQuestion: {query}"
    response = co.generate(prompt=prompt, model="command", max_tokens=300)

    return {"answer": response.generations[0].text.strip()}

# Status check route
@app.get("/status/")
async def status():
    if not app.state.chunks or not app.state.embeddings:
        return {"status": "No document uploaded yet."}
    return {
        "status": "Document uploaded and processed.",
        "chunks": len(app.state.chunks),
        "embeddings": len(app.state.embeddings)
    }

# Ping route
@app.get("/ping/")
async def ping():
    return {"message": "Server is running!"}

# Optional test route
@app.get("/test/")
async def test():
    response = co.generate(
        model="command",
        prompt="What is the capital of France?",
        max_tokens=50
    )
    return {"response": response.generations[0].text.strip()}
