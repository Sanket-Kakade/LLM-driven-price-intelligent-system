# Price Intelligence System
Kaggle competition: https://www.kaggle.com/competitions/mercari-price-suggestion-challenge


> **End-to-end ML + RAG + API deployment project for pricing intelligence and product insights.**

This project implements a production‑ready machine learning system that:

* Predicts optimal product pricing from listing metadata
* Enhances decisions using real comparable listings (vector search)
* Uses an open‑source LLM to suggest a refined price and explain reasoning (RAG‑powered)
* Serves everything via a containerized FastAPI service

It is designed to demonstrate:

* MLOps maturity
* RAG + LLM orchestration
* Model serving best practices
* API deployment & observability mindset

---

## 🎯 Objective

Build an intelligent pricing assistant that:

* ✅ Predicts optimal selling price using ML
* ✅ Retrieves relevant comparables using vector search
* ✅ Generates AI‑based refined price + explanation using open‑source LLM
* ✅ Exposes REST APIs for integration
* ✅ Runs in Docker for production deployment

---

## 🧠 System Overview

### Inputs

| Field             | Description                       |
| ----------------- | --------------------------------- |
| name              | Title of item listing             |
| brand_name        | Brand if available                |
| category_name     | Category path                     |
| item_description  | Text listing description          |
| item_condition_id | Condition score (1‑5)             |
| price             | (optional) Listed price by seller |

### Outputs

* **predicted_price** (from ML model)
* **recommended_price** (LLM‑adjusted using RAG)
* **explanation** (comparables + reasoning)

---

## ⚙️ Architecture

```
User → FastAPI → ML Price Model → Vector DB → LLM (Groq) → Price + Explanation
```

Components:

* Feature extraction (tabular + embeddings)
* Price prediction model (sklearn regression)
* Vector search (FAISS / Chroma)
* LLM inference (open‑source model via Groq API)
* Pydantic request validation & FastAPI serving
* Docker for deployment

---

To stay within repo limits, vector DB is not shipped.
You still get:
* RAG code (retriever + embedder + Groq Llama 3 pipeline)
* ability to rebuild DB locally if needed
* end-to-end pipeline logic demonstrated
* sample RAG outputs showing system behavior (below)

---


## 🏗️ API Endpoints

| Method | Endpoint         | Description                                  |
| ------ | ---------------- | -------------------------------------------- |
| GET    | `/health`        | Health check                                 |
| POST   | `/predict-price` | Return ML predicted price                    |
| POST   | `/rag-price`     | Return recommended price + explanation (RAG) |

### Example

```bash
curl -X POST "http://127.0.0.1:8000/rag-price" \
  -H "Content-Type: application/json" \
  -d '{"name":"Nike shoes", "item_description":"running shoes"}'
```

---

## 🐳 Docker Deployment

Build:

```bash
docker build -t price-intel .
```

Run:

```bash
docker run -p 8000:8000 price-intel
```

---

## 📦 Project Structure

```
src/
 ├── app.py              # FastAPI server
 ├── rag_pipeline.py     # Core ML + RAG pipeline
 ├── model.pkl           # Saved regression model
 └── artifacts/   # Vector DB
Dockerfile
requirements.txt
```

---

## 🧪 Evaluation

* Regression metrics: MAE, RMSE
* RAG grounding check (sample inspection, can use RAG evaluation frameworks like RAGAS here)
* API smoke tests
* Logging & observability hooks

---

## 🤖 Example RAG Output (From My Local Run)

Input:
{
  "name": "MLB Cincinnati Reds T Shirt Size XL",
  "item_description": "No description",
  "category_name": "Men/Tops/T-shirts"
}

Output:
{
  "predicted_price": 12.40,
  "recommended_price": 10.00,
  "explanation": "Comparable Reds T-Shirts range $5–$18. Considering XL size and average condition, fair price ≈ $10."
}

---

## 👤 Author

**Sanket Kakade** — ML Engineering, RAG Systems, Agentic AI