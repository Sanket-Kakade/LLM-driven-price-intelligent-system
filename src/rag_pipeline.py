import os
import sys
import json
import yaml
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from retriever import ProductRetriever
from groq import Groq
import joblib
from features import FeatureBuilder

logger = logging.getLogger("rag_pipeline")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

from dotenv import load_dotenv
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))


class GroqLLM:
    """
    Minimal wrapper around Groq chat completions client.
    Exposes generate(prompt) -> str
    """
    def __init__(self, model_name: str = "llama-3.3-70b-versatile", api_key: Optional[str] = None):
        if Groq is None:
            raise RuntimeError("groq package not installed. `pip install groq` to use Groq LLM.")
        key = api_key or os.getenv("GROQ_API_KEY")
        if not key:
            raise RuntimeError("Groq API key not found. Set GROQ_API_KEY env var or pass api_key in config.")
        # instantiate client
        self.client = Groq(api_key=key)
        self.model = model_name

    def generate(self, prompt: str, temperature: float = 0.2, max_tokens: int = 512) -> str:
        """Call Groq chat completion and return text content (first choice)."""
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens
        )
        # follow Groq shape: completion.choices[0].message.content
        return resp.choices[0].message.content # type: ignore


PROMPT_TEMPLATE = """You are a concise, evidence-driven pricing advisor.

Below is the listing details, suggested price and similar other listings with their price. Your job is to suggest a fair price of the listing and explain your reasoning.
Use ONLY the comparables provided (below) and the model_predicted_price
to produce a compact JSON answer with the following keys:
- recommended_price (float)
- explanation (string)                # 1-3 sentences, grounded only in comparables + predicted price
- sources (list of {{"doc_id": str, "price": float}})   # ids used for reasoning

If comparables are insufficient or unrelated, only then return:
{{"recommended_price": <model_predicted_price>, "recommended_discount_pct": 0.0, "explanation": "insufficient comparables", "sources": []}}

LISTING:
{name_line}

MODEL_PREDICTED_PRICE: {pred_price}

COMPARABLES:
{comparables_table}

Return JSON only, nothing else.
"""
def build_comparables_table(comparables: List[Dict[str, Any]]) -> str:
    """Format comparables into a compact newline table used inside the prompt."""
    rows = []
    for c in comparables:
        doc_id = c.get("doc_id")
        meta = c.get("meta", {}) or {}
        price = meta.get("price", "")
        brand = meta.get("brand_name", "") or ""
        cond = meta.get("item_condition_id", "") or ""
        # use a short snippet of the text for context
        title = c.get("text", "").replace("\n", " ")[:240]
        rows.append(f"{doc_id} | {title} | brand:{brand} | cond:{cond} | price:{price}")
    return "\n".join(rows) if rows else "No comparables found."

class ProductRAGPipeline:
    """
    High-level wrapper that:
     - Loads config
     - Instantiates ProductRetriever (expects index already built in Chroma)
     - Uses GroqLLM for generation
     - Provides answer_listing(...) as main method
    """
    def __init__(self, config_path: str = "config/config.yaml", groq_api_key: Optional[str] = None):
        # load config (resolve path relative to project root)
        self.feature_builder = joblib.load("models/tfidf_lgbm/feature_builder.joblib")
        self.price_model = joblib.load("models/tfidf_lgbm/model.joblib")
        cfg_path = Path(config_path) if Path(config_path).is_file() else (ROOT / config_path)
        if not cfg_path.exists():
            raise FileNotFoundError(f"Config not found at {cfg_path}")
        with open(cfg_path, "r") as f:
            self.cfg = yaml.safe_load(f)

        # init retriever (do not re-index here)
        emb_model = self.cfg.get("embedding", {}).get("model_name", None)
        chroma_dir = self.cfg.get("vector_store", {}).get("persist_path", "artifacts/chroma_store")
        collection_name = self.cfg.get("vector_store", {}).get("collection_name", "products")
        # instantiate ProductRetriever pointing to Chroma persistence
        self.retriever = ProductRetriever(df=None, embedder_name=emb_model, chroma_dir=str(Path(chroma_dir).resolve()), collection_name=collection_name)
        logger.info(f"ProductRetriever initialized (chroma_dir={chroma_dir}, collection={collection_name})")

        # init Groq LLM using config or env
        llm_cfg = self.cfg.get("llm", {})
        model_name = llm_cfg.get("model_name", llm_cfg.get("groq_model", "mixtral-8x7b-32768"))
        api_key = groq_api_key or llm_cfg.get("groq_api_key") or os.getenv("GROQ_API_KEY")
        self.llm = GroqLLM(model_name=model_name, api_key=api_key)
        self.llm_temperature = float(llm_cfg.get("temperature", 0.2))
        self.llm_max_tokens = int(llm_cfg.get("max_tokens", 512))
        logger.info(f"Groq LLM initialized with model={model_name}")

    # -------------------------
    # Main API
    # -------------------------
    def answer_listing(self, listing: Dict[str, Any], seller_listed_price: Optional[float] = None, n_comparables: Optional[int] = None) -> Dict[str, Any]:
        """
        Returns structured response:
        {
            "listing": {...},
            "predicted_price": <float or None>,
            "comparables": [...],
            "llm_raw": <str>,
            "parsed": <dict or None>,
            "error": <str or None>
        }
        """

        try:
            # text = listing.get("name", "") + " " + listing.get("item_description", "")
            # features = self.feature_builder.transform([listing]) 
            # pred_price = float(self.price_model.predict(features)[0])
            from price_modelling import predict_price_from_item
            cat_name = listing.get("category_name") or ""
            parts = [p.strip() for p in cat_name.split("/") if p.strip()]
            cat_main = parts[0] if len(parts) >= 1 else listing.get("cat_main", "missing")
            cat_sub1 = parts[1] if len(parts) >= 2 else listing.get("cat_sub1", "missing")
            cat_sub2 = parts[2] if len(parts) >= 3 else listing.get("cat_sub2", "missing")
            item_for_pred = {
                "name": listing.get("name", ""),
                "item_description": listing.get("item_description", ""),
                "brand_name": listing.get("brand_name", "missing"),
                "cat_main": cat_main,
                "cat_sub1": cat_sub1,
                "cat_sub2": cat_sub2,
                "item_condition_id": listing.get("item_condition_id", 3),
                "shipping": listing.get("shipping", 0)
            }
            pred_res = predict_price_from_item(item_for_pred, self.feature_builder, self.price_model)
            pred_price = pred_res.get("pred_price")  # rounded raw price
        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            pred_price = None
        # 1) retrieve comparables
        k = n_comparables or int(self.cfg.get("retrieval", {}).get("top_k", 5))
        logger.info(f"Retrieving top-{k} comparables for listing")
        comparables = self.retriever.retrieve(listing, n_results=k)

        # 2) build prompt
        name_line = listing.get("name", "").strip()
        pred_price_str = f"{float(pred_price):.2f}" if pred_price is not None else "N/A"

        comparables_table = build_comparables_table(comparables)
        prompt = PROMPT_TEMPLATE.format(name_line=name_line, pred_price=pred_price_str, comparables_table=comparables_table)
        print ('here is the prompt  /n', prompt)
        # append seller_listed_price note if present (LLM can use it to compute discount)
        if seller_listed_price is None:
            # try common fields
            seller_listed_price = listing.get("price") or listing.get("price_listed") or listing.get("listed_price")
        if seller_listed_price is not None:
            prompt += f"\nNote: seller_listed_price = {seller_listed_price}\n"

        logger.debug("Constructed prompt (truncated): %s", prompt[:1000])

        # 3) call Groq LLM
        try:
            raw = self.llm.generate(prompt, temperature=self.llm_temperature, max_tokens=self.llm_max_tokens)
        except Exception as e:
            logger.exception("Groq LLM call failed")
            return {"listing": listing, "predicted_price": pred_price, "comparables": comparables, "llm_raw": None, "parsed": None, "error": str(e)}

        # 4) parse JSON from LLM output (robust substring extraction)
        parsed = None
        try:
            start = raw.find("{")
            end = raw.rfind("}")
            if start != -1 and end != -1 and end > start:
                candidate = raw[start:end+1]
                parsed = json.loads(candidate)
            else:
                parsed = json.loads(raw)
        except Exception as e:
            logger.warning("Failed to parse JSON from LLM output: %s", e)
            return {"listing": listing, "predicted_price": pred_price, "comparables": comparables, "llm_raw": raw, "parsed": None, "error": "json_parse_failed"}

        # 5) basic validation: ensure required keys exist
        expected = {"recommended_price", "recommended_discount_pct", "explanation", "sources"}
        if not isinstance(parsed, dict) or not expected.issubset(set(parsed.keys())):
            logger.warning("LLM returned JSON missing expected keys; returning parsed object for inspection")
            return {"listing": listing, "predicted_price": pred_price, "comparables": comparables, "llm_raw": raw, "parsed": parsed, "error": "missing_keys_in_parsed"}

        # 6) attach grounding info and return
        comp_ids = {str(c.get("doc_id")) for c in comparables}
        sources = parsed.get("sources", []) or []
        valid_sources = [s for s in sources if str(s.get("doc_id")) in comp_ids]
        parsed["valid_sources"] = valid_sources
        parsed["comparables_used"] = comparables

        return {"listing": listing, "predicted_price": pred_price, "comparables": comparables, "llm_raw": raw, "parsed": parsed, "error": None}

# -------------------------
# CLI quick demo
# -------------------------
def _demo():
    # load from project config and run a demo
    cfg_path = "config/config.yaml"
    pipeline = ProductRAGPipeline(config_path=cfg_path)
    listing = {
        "name": "Razer BlackWidow Chroma Keyboard",
        "brand_name": "Razer",
        "category_name": "Electronics/Computers & Tablets/Components & Accessories",
        "item_description": "This keyboard is in great condition and works perfectly.",
        "item_condition_id": 3,
        "price_listed": 5200.0
    }
    res = pipeline.answer_listing(listing, seller_listed_price=65, n_comparables=5)
    return res, json.dumps(res, indent=2, default=str)

if __name__ == "__main__":
    _demo()