import faiss
import numpy as np
import pandas as pd
from pathlib import Path
from sentence_transformers import SentenceTransformer

from app.classifier  import predict_intent
from app.preprocessor import clean_text

# ── Paths ──────────────────────────────────────────────────────────
FAISS_PATH      = Path("models/faiss_index.bin")
EMBEDDINGS_PATH = Path("models/faq_embeddings.npy")
FAQ_PATH        = Path("models/faqs.csv")

# ── Load everything once at startup ────────────────────────────────
print("⚙️  Loading RAG components...")

embedder       = SentenceTransformer("all-MiniLM-L6-v2")
index          = faiss.read_index(str(FAISS_PATH))
faq_embeddings = np.load(str(EMBEDDINGS_PATH))
faq_df         = pd.read_csv(FAQ_PATH)

print(f"✅ FAISS index loaded  — {index.ntotal} entries")
print(f"✅ FAQ dataframe loaded — {len(faq_df)} entries")


# ── Retrieval ──────────────────────────────────────────────────────
def retrieve_top_k(query: str, k: int = 3) -> list:
    query_vec = embedder.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(query_vec)

    scores, indices = index.search(query_vec, k)

    results = []
    for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
        results.append({
            "rank":   rank + 1,
            "intent": faq_df.iloc[idx]["intent"],
            "answer": faq_df.iloc[idx]["answer"],
            "score":  round(float(score), 4),
        })
    return results


# ── Full RAG pipeline ──────────────────────────────────────────────
def rag_pipeline(user_query: str, top_k: int = 3, threshold: float = 0.5) -> dict:
    # Step 1 — Classify
    classification = predict_intent(user_query, threshold)
    intent         = classification["intent"]
    confidence     = classification["confidence"]

    # Step 2 — Retrieve
    retrieved = retrieve_top_k(user_query, k=top_k)

    # Step 3 — Fallback check
    if intent == "fallback":
        return {
            "query":      user_query,
            "intent":     "fallback",
            "confidence": confidence,
            "answer":     "I'm not sure I understood that. Could you rephrase?",
            "sources":    [],
        }

    # Step 4 — Smart merge: prefer classifier intent over top-1 semantic
    intent_match = next(
        (r for r in retrieved if r["intent"] == intent), None
    )
    best = intent_match if intent_match else retrieved[0]

    return {
        "query":      user_query,
        "intent":     intent,
        "confidence": confidence,
        "answer":     best["answer"],
        "sources":    retrieved,
    }