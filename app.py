"""
ASHA Health Chatbot - RAG-based implementation
Uses retrieval-augmented generation with:
- Sentence-transformers + FAISS for semantic retrieval
- Google Gemini API for response generation
"""

import os
from flask import Flask, request, jsonify, render_template
import google.generativeai as genai
from dotenv import load_dotenv
from nlp_engine import RAGEngine

# Load environment variables
load_dotenv()

# Configuration
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
CSV_PATH = os.getenv("DATA_PATH", "health_data.csv")
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.5"))
TOP_K_RETRIEVAL = int(os.getenv("TOP_K_RETRIEVAL", "3"))
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")

# Validate API key
if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY environment variable is not set. Please add it to your .env file.")

app = Flask(__name__)

# Configure Gemini
genai.configure(api_key=GOOGLE_API_KEY)
gemini_model = genai.GenerativeModel(GEMINI_MODEL)

# Initialize RAG Engine
print("Initializing RAG Engine...")
rag_engine = RAGEngine(
    csv_path=CSV_PATH,
    similarity_threshold=SIMILARITY_THRESHOLD,
    top_k=TOP_K_RETRIEVAL
)
print("RAG Engine initialized successfully!")


def generate_response_with_rag(query: str, language: str = "auto") -> dict:
    """
    Generate response using RAG:
    1. Retrieve relevant context from knowledge base
    2. Generate response using Gemini with retrieved context
    """
    # Detect language if auto
    if language == "auto":
        detected_lang, _ = rag_engine.detect_language(query)
    else:
        detected_lang = language

    # Retrieve relevant context
    context_string, retrieved_docs = rag_engine.get_context_for_generation(query, detected_lang)

    if not retrieved_docs:
        return {
            "response": "I could not find relevant health information for your query. Please consult a healthcare professional.",
            "language": detected_lang,
            "source": "fallback",
            "retrieved_count": 0
        }

    # Build prompt for Gemini with retrieved context only (not entire CSV)
    prompt = f"""You are the ASHA Assistant bot, a helpful health Q&A assistant for rural India.
Answer the user's question using ONLY the provided Context below.

Guidelines:
- Use the information from the retrieved context to answer accurately.
- If the user greets you (e.g., "Hello", "Namaste", "Vanakkam"), respond warmly and briefly.
- If the context doesn't contain enough information, say: "Based on available information, I recommend consulting a healthcare professional for this specific query."
- Answer in the same language as the user's question (English, Hindi, Tamil, etc.).
- Keep responses concise but complete.
- Include actionable advice when available (e.g., "Visit your PHC for testing").

Retrieved Context:
{context_string}

User Question: {query}

Helpful Response:"""

    try:
        response = gemini_model.generate_content(prompt)
        generated_text = response.text.strip()
        
        return {
            "response": generated_text,
            "language": detected_lang,
            "source": "rag_gemini",
            "retrieved_count": len(retrieved_docs),
            "top_score": f"{retrieved_docs[0]['score']:.4f}" if retrieved_docs else "0.0000"
        }
    except Exception as e:
        # Fallback to best retrieved response if Gemini fails
        if retrieved_docs:
            return {
                "response": retrieved_docs[0]["response"],
                "language": retrieved_docs[0]["language"],
                "source": "rag_retrieval_fallback",
                "retrieved_count": len(retrieved_docs),
                "error": str(e)
            }
        return {
            "response": "An error occurred. Please try again or consult a healthcare professional.",
            "language": detected_lang,
            "source": "error",
            "error": str(e)
        }


# ============== Web Routes ==============

@app.route("/", methods=["GET", "POST"])
def home():
    """Web interface for the chatbot"""
    answer = ""
    query = ""
    if request.method == "POST":
        query = request.form.get("query", "").strip()
        language = request.form.get("language", "auto")
        if query:
            result = generate_response_with_rag(query, language)
            answer = result.get("response", "")
    return render_template("index.html", answer=answer, query=query)


# ============== API Routes ==============

@app.route("/api/chat", methods=["POST"])
def api_chat():
    """API endpoint for chat - returns JSON response"""
    payload = request.get_json(force=True, silent=True)
    if not payload:
        return jsonify({"error": "Invalid JSON payload"}), 400

    message = payload.get("message", "").strip()
    if not message:
        return jsonify({"error": "Empty message"}), 400

    language = payload.get("language", "auto")
    result = generate_response_with_rag(message, language)
    return jsonify(result), 200


@app.route("/api/retrieve", methods=["POST"])
def api_retrieve():
    """API endpoint for retrieval only (without generation)"""
    payload = request.get_json(force=True, silent=True)
    if not payload:
        return jsonify({"error": "Invalid JSON payload"}), 400

    message = payload.get("message", "").strip()
    if not message:
        return jsonify({"error": "Empty message"}), 400

    language = payload.get("language", "auto")
    result = rag_engine.get_response(message, language)
    return jsonify(result), 200


@app.route("/api/languages", methods=["GET"])
def api_languages():
    """Get supported languages"""
    langs = [
        {"code": "auto", "name": "Auto Detect"},
        {"code": "en", "name": "English"},
        {"code": "hi", "name": "Hindi"},
        {"code": "ta", "name": "Tamil"},
        {"code": "ml", "name": "Malayalam"},
        {"code": "kn", "name": "Kannada"},
    ]
    return jsonify(langs)


@app.route("/health", methods=["GET"])
def health_check():
    """Health check endpoint"""
    return jsonify({
        "status": "ASHA RAG Chatbot API running",
        "model": GEMINI_MODEL,
        "indexed_documents": rag_engine.index.ntotal if rag_engine.index else 0,
        "similarity_threshold": SIMILARITY_THRESHOLD,
        "top_k_retrieval": TOP_K_RETRIEVAL
    })


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    debug = os.getenv("DEBUG", "True").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug)