from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.schemas    import QueryRequest, QueryResponse, ClassifyResponse, FAQResponse
from app.classifier import predict_intent
from app.rag        import retrieve_top_k, rag_pipeline

# ── App setup ──────────────────────────────────────────────────────
app = FastAPI(
    title       = "Ticket Classifier & FAQ Retrieval API",
    description = "Intent classification + mini RAG pipeline for support tickets",
    version     = "1.0.0"
)

# ── CORS — allows your UI to call the API ──────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["*"],  # tighten this in production
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)


# ── Health check ───────────────────────────────────────────────────
@app.get("/")
def root():
    return {"status": "ok", "message": "API is running"}


# ── Endpoint 1: classify only ──────────────────────────────────────
@app.post("/classify", response_model=ClassifyResponse)
def classify(request: QueryRequest):
    """
    Returns predicted intent + confidence score.
    """
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    result = predict_intent(request.text)
    return result


# ── Endpoint 2: FAQ retrieval only ────────────────────────────────
@app.post("/faq", response_model=FAQResponse)
def faq_search(request: QueryRequest):
    """
    Returns top-3 semantically similar FAQ entries.
    """
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    sources = retrieve_top_k(request.text, k=3)
    return {
        "query":   request.text,
        "sources": sources,
    }


# ── Endpoint 3: full RAG pipeline (main endpoint for UI) ──────────
@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    """
    Full pipeline: classify intent → retrieve FAQs → return best answer.
    This is the main endpoint your UI should call.
    """
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    result = rag_pipeline(request.text)
    return result