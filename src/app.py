# src/app.py
import os
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv


# load env vars (Groq key, etc.)
load_dotenv()

# import your RAG pipeline
from rag_pipeline import ProductRAGPipeline

app = FastAPI(title="Price Intelligence API")


# init pipeline once on startup
try:
    pipeline = ProductRAGPipeline()
except Exception as e:
    raise RuntimeError(f"Failed to load pipeline: {e}")


# ---------------------------
# Request schemas
# ---------------------------
class ListingInput(BaseModel):
    name: str
    brand_name: str = None
    category_name: str = None
    item_description: str = None
    item_condition_id: float = None
    price: float = None


# ---------------------------
# Endpoints
# ---------------------------

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict-price")
def predict_price(item: ListingInput):
    """Return ML model price only."""
    try:
        # this calls pipeline's prediction utility
        result = pipeline.answer_listing(item.dict())
        pred = result['predicted_price']
        return {"predicted_price": pred}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/rag-price")
def rag_price(item: ListingInput):
    """Return Adjusted price and explanation using Llama 3.1 model."""
    try:
        # step 1: ML model prediction
        result = pipeline.answer_listing(item.dict())
        # step 2: Recommend price using RAG pipeline
        res = result['parsed']['recommended_price']
        explanation= result['parsed']['explanation']
        return {'recommended_price': res, 'explanation': explanation}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ---------------------------
# Run local dev server
# ---------------------------
if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
