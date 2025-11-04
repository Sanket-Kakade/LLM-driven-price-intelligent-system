import os
import json
import joblib
import yaml
import re
from pathlib import Path
from typing import Dict, Any, Tuple, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import mean_squared_error, r2_score
from scipy.sparse import hstack
import lightgbm as lgb
from features import FeatureBuilder

CONFIG_PATH = "config/config.yaml"

TFIDF_MAX_FEATURES = 50000 #Max no. of features for TF-IDF
SVD_COMPONENTS = 500 #No. of components for SVD reduction
TOP_BRANDS = 5000 #No. of top brands to keep for encoding
OUTLIER_MAX_PRICE = 2000.0  # cap high prices for stability
RANDOM_STATE = 42 
DEFAULT_MODEL_DIR = "models/tfidf_lgbm"


def load_config(path: str = CONFIG_PATH) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    with open(p, "r") as f:
        return yaml.safe_load(f)



def clean_text(x: Optional[str]) -> str:
    if pd.isna(x) or x is None:
        return ""
    s = str(x)
    s = s.replace("\n", " ").strip()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"(?i)no description yet", "", s)
    return s

def rmsle_from_originals(y_true_price: np.ndarray, y_pred_price: np.ndarray) -> float:
    eps = 1e-9
    y_true = np.array(y_true_price).astype(float)
    y_pred = np.array(y_pred_price).astype(float)
    y_pred = np.maximum(y_pred, eps)
    return float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)))

def load_and_clean(path: str, verbose: bool = True) -> pd.DataFrame:
    """
    Load CSV/TSV (detects separators), clean required columns and return dataframe
    with columns:
      name, item_description, brand_name, category_name, item_condition_id, shipping, price, log_price, cat_main, cat_sub1, cat_sub2
    """
    if path.endswith(".tsv") or path.endswith(".txt"):
        df = pd.read_csv(path, sep="\t")
    else:
        try:
            df = pd.read_csv(path)
        except Exception:
            df = pd.read_csv(path, sep="\t")

    expected = ["name", "item_condition_id", "category_name", "brand_name", "price", "shipping", "item_description"]
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in dataset: {missing}")

    # basic cleaning and types
    df["name"] = df["name"].fillna("").astype(str).apply(clean_text)
    df["item_description"] = df["item_description"].fillna("").astype(str).apply(clean_text)
    df["brand_name"] = df["brand_name"].fillna("missing").astype(str)
    df["category_name"] = df["category_name"].fillna("missing/missing/missing").astype(str)
    df["shipping"] = df["shipping"].fillna(0).astype(int)
    df["item_condition_id"] = df["item_condition_id"].fillna(3).astype(int)

    # split category into 3 levels (robust)
    cats = df["category_name"].str.split("/", n=2, expand=True)
    cats.columns = ["cat_main", "cat_sub1", "cat_sub2"]
    for c in cats.columns:
        cats[c] = cats[c].fillna("missing").astype(str)
    df = pd.concat([df, cats], axis=1)

    # filter and clip price
    df = df[df["price"].notnull()].copy()
    df = df[df["price"] > 0]
    df["price"] = df["price"].clip(upper=OUTLIER_MAX_PRICE)

    # log target
    df["log_price"] = np.log1p(df["price"].astype(float))

    if verbose:
        print(f"[data] Loaded {len(df)} rows. Price range: {df['price'].min():.2f} - {df['price'].max():.2f}")
        print("[data] Top categories:", df["cat_main"].value_counts().index[:5].tolist())
        print("[data] Top brands:", df["brand_name"].value_counts().index[:5].tolist())

    return df

# class FeatureBuilder:
#     """
#     Builds features:
#       - text vector: TfidfVectorizer -> TruncatedSVD (dense)
#       - brand: top-N label encoded (others -> __other__)
#       - categories: label encoders for each of cat_main / cat_sub1 / cat_sub2
#       - numeric: item_condition_id, shipping
#     Save / load via joblib.
#     """
#     def __init__(self,
#                  tfidf_max_features: int = TFIDF_MAX_FEATURES,
#                  svd_components: int = SVD_COMPONENTS,
#                  top_brands: int = TOP_BRANDS):
#         self.tfidf_max_features = tfidf_max_features
#         self.svd_components = svd_components
#         self.top_brands = top_brands

#         self.tfidf: Optional[TfidfVectorizer] = None
#         self.svd: Optional[TruncatedSVD] = None
#         self.brand_encoder: Optional[LabelEncoder] = None
#         self.cat_encoders: Dict[str, LabelEncoder] = {}
#         self.fitted = False
#         self._text_dim = None

#     def fit(self, df: pd.DataFrame):
#         # build text field
#         df = df.copy()
#         df["text"] = (df["name"].fillna("") + " " + df["item_description"].fillna("")).astype(str)

#         # TF-IDF
#         self.tfidf = TfidfVectorizer(max_features=self.tfidf_max_features, ngram_range=(1,2), stop_words="english")
#         X_text_sparse = self.tfidf.fit_transform(df["text"])
#         # SVD reduction
#         self.svd = TruncatedSVD(n_components=self.svd_components, random_state=RANDOM_STATE)
#         X_text_reduced = self.svd.fit_transform(X_text_sparse)
#         self._text_dim = X_text_reduced.shape[1]

#         # brand top-N
#         brand_counts = df["brand_name"].value_counts()
#         top_brands = set(brand_counts.nlargest(self.top_brands).index.tolist())
#         df["_brand_top"] = df["brand_name"].where(df["brand_name"].isin(top_brands), other="__other__")
#         self.brand_encoder = LabelEncoder()
#         self.brand_encoder.fit(df["_brand_top"].astype(str))

#         # category encoders
#         for col in ["cat_main", "cat_sub1", "cat_sub2"]:
#             le = LabelEncoder()
#             le.fit(df[col].astype(str))
#             self.cat_encoders[col] = le

#         self.fitted = True
#         return self

#     def transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, Dict[str, Any]]:
#         if not self.fitted:
#             raise RuntimeError("FeatureBuilder must be fitted before transform()")

#         df_ = df.copy()
#         df_["text"] = (df_["name"].fillna("") + " " + df_["item_description"].fillna("")).astype(str)

#         # text features (dense after SVD)
#         X_text_sparse = self.tfidf.transform(df_["text"])  # type: ignore
#         X_text_reduced = self.svd.transform(X_text_sparse)  # type: ignore

#         # brand mapping (top-N)
#         brand_top = df_["brand_name"].where(df_["brand_name"].isin(self.brand_encoder.classes_), other="__other__") # type: ignore
#         brand_idx = self.brand_encoder.transform(brand_top.astype(str)).reshape(-1,1) # type: ignore

#         # categories: label encoding with unseen handling (map unseen -> new index = len(classes))
#         cat_feats = []
#         for col, le in self.cat_encoders.items():
#             vals = df_[col].astype(str).tolist()
#             mapped = []
#             for v in vals:
#                 if v in le.classes_:
#                     mapped.append(int(np.where(le.classes_ == v)[0][0]))
#                 else:
#                     mapped.append(len(le.classes_))  # unseen index
#             cat_feats.append(np.array(mapped).reshape(-1,1))
#         X_cats = np.hstack(cat_feats)

#         # numeric features
#         X_num = df_[["item_condition_id", "shipping"]].fillna(0).astype(float).values

#         # combine all dense arrays
#         X_final = np.hstack([X_text_reduced, brand_idx, X_cats, X_num])

#         meta = {"text_dim": X_text_reduced.shape[1], "brand_dim": brand_idx.shape[1], "cat_dim": X_cats.shape[1]}
#         return X_final, meta

    def save(self, dirpath: str):
        os.makedirs(dirpath, exist_ok=True)
        joblib.dump(self, os.path.join(dirpath, "feature_builder.joblib"))

    @staticmethod
    def load(dirpath: str):
        return joblib.load(os.path.join(dirpath, "feature_builder.joblib"))

def train_lightgbm(X_train: np.ndarray, y_train: np.ndarray, X_valid: np.ndarray, y_valid: np.ndarray,
                   params: Optional[Dict[str, Any]] = None, num_boost_round: int = 1000):
    params = params or {
        "objective": "regression",
        "metric": "rmse",
        "verbosity": -1,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "seed": RANDOM_STATE
    }
    dtrain = lgb.Dataset(X_train, label=y_train)
    dvalid = lgb.Dataset(X_valid, label=y_valid, reference=dtrain)
    model = lgb.train(params, dtrain, valid_sets=[dvalid], num_boost_round=num_boost_round,) # type: ignore
    return model

def eval_model_on_holdout(model, X_test: np.ndarray, y_test_log: np.ndarray) -> Dict[str, float]:
    # LightGBM returns log-pred directly if trained on log target
    if isinstance(model, lgb.basic.Booster):
        pred_log = model.predict(X_test, num_iteration=model.best_iteration or None)
    else:
        pred_log = model.predict(X_test)
    y_pred = np.expm1(pred_log) # type: ignore
    y_true = np.expm1(y_test_log)
    rmsle = rmsle_from_originals(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_test_log, pred_log)) # type: ignore
    return {"rmsle": rmsle, "rmse": rmse, "r2_on_log": r2}

# -------------------------
# End-to-end training pipeline
# -------------------------
def train_pipeline(df: pd.DataFrame, save_dir: str = DEFAULT_MODEL_DIR, test_size: float = 0.15, random_state: int = RANDOM_STATE) -> Dict[str, Any]:
    """
    Fit FeatureBuilder on df, build train/valid split, train LightGBM on log_price, evaluate and persist artifacts.
    Returns dict with model, feature_builder, metrics.
    """
    os.makedirs(save_dir, exist_ok=True)

    fb = FeatureBuilder()
    fb.fit(df)

    X_all, meta = fb.transform(df)
    y_all = df["log_price"].values

    X_train, X_test, y_train, y_test = train_test_split(X_all, y_all, test_size=test_size, random_state=random_state)

    model = train_lightgbm(X_train, y_train, X_test, y_test,num_boost_round=500)

    metrics = eval_model_on_holdout(model, X_test, y_test)

    # persist
    # Save LightGBM booster via joblib (works for Booster objects) OR save model file
    model_path = os.path.join(save_dir, "model.joblib")
    joblib.dump(model, model_path)
    fb.save(save_dir)

    meta_info = {
        "text_encoder": "tfidf_svd",
        "model_type": "lightgbm",
        "metrics": metrics
    }
    with open(os.path.join(save_dir, "meta.json"), "w") as f:
        json.dump(meta_info, f, indent=2)

    print("[train] finished. metrics:", metrics)
    return {"model": model, "feature_builder": fb, "metrics": metrics}

# -------------------------
# Inference helper for pipeline consumption
# -------------------------
def predict_price_from_item(item: Dict[str, Any], fb: FeatureBuilder, model) -> Dict[str, Any]:
    """
    Given a single item dict, returns predicted log price and raw price (rounded).
    Expects item keys: name, item_description, brand_name, cat_main, cat_sub1, cat_sub2, item_condition_id, shipping
    """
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
    if isinstance(model, lgb.basic.Booster):
        log_pred = model.predict(X_tmp, num_iteration=model.best_iteration or None)[0] # type: ignore
    else:
        log_pred = model.predict(X_tmp)[0]
    price_pred = float(np.expm1(log_pred)) # type: ignore
    return {"pred_log_price": float(log_pred), "pred_price": round(price_pred, 2), "meta": meta} # type: ignore


if __name__ == "__main__":
    cfg = load_config(CONFIG_PATH)
    hardcoded_train_path = "/home/sanket/Documents/sanket/Sanket-DS/DS/HGInsights_assignment/mercari-price-suggestion-challenge/mercari-price-advisor/data/train.tsv" #cfg.get("data", {}).get("train_path", "data/mercari_train.csv")
    train_path = os.environ.get("TRAIN_PATH", hardcoded_train_path)

    print("[train] loading data from:", train_path)
    df = load_and_clean(train_path)

    # optional quick-sample mode to speed up dev
    sample_frac = 1 # float(os.environ.get("SAMPLE_FRAC", "1.0"))
    if sample_frac < 1.0:
        df = df.sample(frac=sample_frac, random_state=RANDOM_STATE).reset_index(drop=True)
        print(f"[train] downsampled to {len(df)} rows for faster dev")

    artifacts = train_pipeline(df, save_dir=DEFAULT_MODEL_DIR)
    print("[train] artifacts written to:", DEFAULT_MODEL_DIR)