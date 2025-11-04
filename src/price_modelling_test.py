import os
import sys
import re
import json
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Tuple, Any
import yaml
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import mean_squared_error, r2_score
from scipy.sparse import hstack
import lightgbm as lgb
from sentence_transformers import SentenceTransformer

config_path= "config/config.yaml"

def load_config(path="config/config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)
cfg = load_config(config_path)
train_path= cfg.get("data").get("train_path", "data/mercari_train.csv")

# -------------------------
# Config / constants
# -------------------------
TEXT_ENCODER = "sbert"  # "tfidf" or "sbert"
TFIDF_MAX_FEATURES = 50000
SVD_COMPONENTS = 100
SBERT_MODEL_NAME = "all-MiniLM-L6-v2"  
TOP_BRANDS = 5000  
OUTLIER_MAX_PRICE = 2000  # clip extremely large prices if present
RANDOM_STATE = 42


# -------------------------
# Utilities
# -------------------------
def clean_text(x: str) -> str:
    if pd.isna(x):
        return ""
    s = str(x)
    # basic cleaning: remove newlines, excessive whitespace, boilerplate
    s = s.replace("\n", " ").strip()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"(?i)no description yet", "", s)  # drop boilerplate
    return s


# -------------------------
# 1) Data loading & cleaning
# -------------------------
def load_and_clean(path: str, verbose: bool = True) -> pd.DataFrame:
    """
    Load TSV/CSV with flexible separator detection. Clean basic fields.
    Must produce columns:
      name, item_condition_id, category_name, brand_name, price, shipping, item_description
    """
    # try common separators
    if path.endswith(".tsv") or path.endswith(".txt"):
        df = pd.read_csv(path, sep="\t")
    else:
        # try comma, fallback to tab
        try:
            df = pd.read_csv(path)
        except Exception:
            df = pd.read_csv(path, sep="\t")

    # ensure expected columns exist
    expected = ["name", "item_condition_id", "category_name", "brand_name", "price", "shipping", "item_description"]
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in dataset: {missing}")

    # Basic cleaning
    df["name"] = df["name"].fillna("").astype(str).apply(clean_text)
    df["item_description"] = df["item_description"].fillna("").astype(str).apply(clean_text)
    df["brand_name"] = df["brand_name"].fillna("missing").astype(str)
    df["category_name"] = df["category_name"].fillna("missing/missing/missing").astype(str)
    df["shipping"] = df["shipping"].fillna(0).astype(int)
    df["item_condition_id"] = df["item_condition_id"].fillna(3).astype(int)

    # split category hierarchy into three levels (robust)
    cats = df["category_name"].str.split("/", n=2, expand=True)
    cats.columns = ["cat_main", "cat_sub1", "cat_sub2"]
    # fill missing pieces
    for c in cats.columns:
        cats[c] = cats[c].fillna("missing").astype(str)
    df = pd.concat([df, cats], axis=1)

    # Filter / clip price outliers (practical)
    df = df[df["price"].notnull()].copy()
    df = df[df["price"] > 0]  # drop free or negative
    # clip extremely large for stable training; you can adjust
    df["price"] = df["price"].clip(upper=OUTLIER_MAX_PRICE)

    # log target
    df["log_price"] = np.log1p(df["price"])

    if verbose:
        print(f"Loaded {len(df)} rows. Price range: {df['price'].min():.2f} - {df['price'].max():.2f}")
        print("Top categories:", df["cat_main"].value_counts().index[:5].tolist())
        print("Top brands:", df["brand_name"].value_counts().index[:5].tolist())

    return df


# -------------------------
# 2) Feature engg
# -------------------------
class FeatureBuilder:
    """
    Build features for modeling. Supports two text pipeline types:
      - 'tfidf' : TfidfVectorizer -> TruncatedSVD
      - 'sbert' : SentenceTransformer embeddings (dense)
    """
    def __init__(self, text_encoder: str = "tfidf"):
        assert text_encoder in ("tfidf", "sbert"), "text_encoder must be 'tfidf' or 'sbert'"
        self.text_encoder = text_encoder
        self.tfidf = None
        self.svd = None
        self.sbert = None
        self.brand_encoder = None
        self.cat_encoders = {}
        self.fitted = False

    def fit(self, df: pd.DataFrame):
        # 1) prepare textual field
        df["text"] = (df["name"].fillna("") + " " + df["item_description"].fillna("")).astype(str)

        if self.text_encoder == "tfidf":
            self.tfidf = TfidfVectorizer(max_features=TFIDF_MAX_FEATURES, ngram_range=(1, 2), stop_words="english")
            X_text = self.tfidf.fit_transform(df["text"])
            # reduce dimensionality
            self.svd = TruncatedSVD(n_components=SVD_COMPONENTS, random_state=RANDOM_STATE)
            X_text_reduced = self.svd.fit_transform(X_text)
            self._text_dim = X_text_reduced.shape[1]
        else:  # sbert
            self.sbert = SentenceTransformer(SBERT_MODEL_NAME)
            # compute dense embeddings (may take time)
            X_text_reduced = self.sbert.encode(df["text"].tolist(), show_progress_bar=True, batch_size=64)
            self._text_dim = X_text_reduced.shape[1]

        # 2) encode brand (top-N)
        brand_counts = df["brand_name"].value_counts()
        top_brands = set(brand_counts.nlargest(TOP_BRANDS).index.tolist())
        df["_brand_top"] = df["brand_name"].where(df["brand_name"].isin(top_brands), other="__other__")
        self.brand_encoder = LabelEncoder()
        self.brand_encoder.fit(df["_brand_top"].astype(str))

        # 3) encode categories (main, sub1, sub2) using LabelEncoder per level
        for col in ["cat_main", "cat_sub1", "cat_sub2"]:
            le = LabelEncoder()
            le.fit(df[col].astype(str))
            self.cat_encoders[col] = le

        self.fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, Dict[str, Any]]:
        assert self.fitted, "FeatureBuilder must be fit before transform"
        df_ = df.copy()
        df_["text"] = (df_["name"].fillna("") + " " + df_["item_description"].fillna("")).astype(str)

        # Text features
        if self.text_encoder == "tfidf":
            X_text = self.tfidf.transform(df_["text"]) # type: ignore
            X_text_reduced = self.svd.transform(X_text) # type: ignore
        else:
            X_text_reduced = self.sbert.encode(df_["text"].tolist(), show_progress_bar=False, batch_size=64) # type: ignore

        # brand
        brand_top = df_["brand_name"].where(df_["brand_name"].isin(self.brand_encoder.classes_), other="__other__") # type: ignore
        brand_idx = self.brand_encoder.transform(brand_top.astype(str)).reshape(-1, 1) # type: ignore

        # categories
        cat_feats = []
        for col, le in self.cat_encoders.items():
            vals = df_[col].astype(str)
            # unseen categories -> assign new label via mapping if possible, else add -1
            # LabelEncoder will throw if unseen labels are present; handle gracefully
            mapped = []
            for v in vals:
                if v in le.classes_:
                    mapped.append(np.where(le.classes_ == v)[0][0])
                else:
                    # assign last index + 1 for unseen (or 0)
                    mapped.append(len(le.classes_))  # new category index
            cat_feats.append(np.array(mapped).reshape(-1, 1))
        X_cats = np.hstack(cat_feats)

        # numeric features
        X_num = df_[["item_condition_id", "shipping"]].fillna(0).astype(float).values

        # combine
        # If X_text_reduced is sparse? For tfidf -> after SVD it's dense numpy array.
        X_final = np.hstack([X_text_reduced, brand_idx, X_cats, X_num])

        # return also meta info for debug
        meta = {"text_dim": X_text_reduced.shape[1], "brand_dim": brand_idx.shape[1], "cat_dims": X_cats.shape[1]}

        return X_final, meta

    def save(self, path: str):
        os.makedirs(path, exist_ok=True)
        joblib.dump(self, os.path.join(path, "feature_builder.joblib"))

    @staticmethod
    def load(path: str):
        return joblib.load(os.path.join(path, "feature_builder.joblib"))


# -------------------------
# 3) Modeling helpers
# -------------------------
def rmsle_from_originals(y_true_price: np.ndarray, y_pred_price: np.ndarray) -> float:
    """
    Compute RMSLE given actual and predicted raw prices (non-log).
    Use np.log1p inside to avoid math mistakes.
    """
    eps = 1e-9
    y_true = np.array(y_true_price).astype(float)
    y_pred = np.array(y_pred_price).astype(float)

    # clip negative predictions (shouldn't happen) to small positive
    y_pred = np.maximum(y_pred, eps)

    return float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)))


def train_ridge(X: np.ndarray, y_log: np.ndarray) -> Ridge:
    model = Ridge(alpha=1.0, random_state=RANDOM_STATE)
    model.fit(X, y_log)
    return model


def eval_model_on_holdout(model, X_test: np.ndarray, y_test_log: np.ndarray) -> Dict[str, float]:
    pred_log = model.predict(X_test)
    # convert back to price
    y_pred = np.expm1(pred_log)
    y_true = np.expm1(y_test_log)
    rmsle = rmsle_from_originals(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_test_log, pred_log))
    return {"rmsle": rmsle, "rmse": rmse, "r2_on_log": r2}


def train_lightgbm(X_train: np.ndarray, y_train_log: np.ndarray,
                   X_valid: np.ndarray, y_valid_log: np.ndarray, params: dict = None): # type: ignore

    params = params or {
        "objective": "regression",
        "metric": "rmse",
        "verbosity": -1,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "seed": RANDOM_STATE
    }
    train_data = lgb.Dataset(X_train, label=y_train_log)
    valid_data = lgb.Dataset(X_valid, label=y_valid_log)
    model = lgb.train(params, train_data, valid_sets=[valid_data], num_boost_round=2000, early_stopping_rounds=50, verbose_eval=100) # type: ignore
    return model


# -------------------------
# 4) End-to-end training function
# -------------------------
def train_pipeline(df: pd.DataFrame, text_encoder: str = "tfidf", model_type: str = "ridge", save_dir: str = "models/") -> Dict[str, Any]:
    """
    Full training pipeline returning artifacts and evaluation results.
    model_type: "ridge" or "lightgbm"
    """
    os.makedirs(save_dir, exist_ok=True)

    fb = FeatureBuilder(text_encoder=text_encoder)
    fb.fit(df)

    # transform full dataset
    X_all, meta = fb.transform(df)
    y_all = df["log_price"].values

    # train/test split (random)
    X_train, X_test, y_train, y_test = train_test_split(X_all, y_all, test_size=0.2, random_state=RANDOM_STATE)

    if model_type == "ridge":
        model = train_ridge(X_train, y_train)
    elif model_type == "lightgbm":
        model = train_lightgbm(X_train, y_train, X_test, y_test)
    else:
        raise ValueError("Unsupported model_type")

    # evaluate
    metrics = eval_model_on_holdout(model, X_test, y_test)

    # persist artifacts
    joblib.dump(model, os.path.join(save_dir, "model.joblib"))
    fb.save(save_dir)

    # Also save a small metadata file
    meta_info = {"text_encoder": text_encoder, "model_type": model_type, "metrics": metrics}
    with open(os.path.join(save_dir, "meta.json"), "w") as f:
        json.dump(meta_info, f, indent=2)

    print("Training finished. Metrics:", metrics)
    return {"model": model, "feature_builder": fb, "metrics": metrics}


# -------------------------
# 5) Inference convenience function
# -------------------------
def predict_price_from_item(item: Dict[str, Any], fb: FeatureBuilder, model) -> Dict[str, Any]:
    """
    item: dict with keys matching columns: name, item_description, brand_name, cat_main, cat_sub1, cat_sub2, item_condition_id, shipping
    returns predicted raw price and log_price
    """
    # Build temp df with required columns
    tmp = pd.DataFrame([{
        "name": item.get("name", ""),
        "item_description": item.get("item_description", ""),
        "brand_name": item.get("brand_name", "missing"),
        "cat_main": item.get("cat_main", "missing"),
        "cat_sub1": item.get("cat_sub1", "missing"),
        "cat_sub2": item.get("cat_sub2", "missing"),
        "item_condition_id": item.get("item_condition_id", 3),
        "shipping": item.get("shipping", 0)
    }])

    X_tmp, meta = fb.transform(tmp)
    log_pred = model.predict(X_tmp)[0]
    price_pred = float(np.expm1(log_pred))
    return {"pred_log_price": float(log_pred), "pred_price": round(price_pred, 2), "meta": meta}


if __name__ == "__main__":
    # Example: run pipeline on train file
    # Update path to your file
    TRAIN_PATH = train_path+"train.tsv"  # change to your path

    # Load & clean
    df = load_and_clean(TRAIN_PATH)

    # quick downsample, if required during development
    df = df.sample(frac=0.2, random_state=RANDOM_STATE).reset_index(drop=True)
    # artifacts = train_pipeline(df, text_encoder="tfidf", model_type="ridge", save_dir="models/tfidf_ridge")
    artifacts = train_pipeline(df, text_encoder="sbert", model_type="ridge", save_dir="models/sbert_ridge")

    # Example prediction
    fb_loaded = artifacts["feature_builder"]
    model_loaded = artifacts["model"]
    sample_item = {
        "name": "Razer BlackWidow Chroma Keyboard",
        "item_description": "This keyboard is in great condition and works perfectly.",
        "brand_name": "Razer",
        "cat_main": "Electronics",
        "cat_sub1": "Computers & Tablets",
        "cat_sub2": "Components & Accessories",
        "item_condition_id": 3,
        "shipping": 0
    }
    pred = predict_price_from_item(sample_item, fb_loaded, model_loaded)
    print("Sample prediction:", pred)

    # If using SBERT model:
    artifacts_sbert = train_pipeline(df, text_encoder="sbert", model_type="ridge", save_dir="models/sbert_ridge")
    # note: SBERT requires the sentence-transformers package and will compute dense embeddings.
