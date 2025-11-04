# src/features.py

import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import LabelEncoder
import os
import joblib
from typing import Dict, Any, Tuple, Optional


TFIDF_MAX_FEATURES = 50000 #Max no. of features for TF-IDF
SVD_COMPONENTS = 100 #No. of components for SVD reduction
TOP_BRANDS = 5000 #No. of top brands to keep for encoding
OUTLIER_MAX_PRICE = 2000.0  # cap high prices for stability
RANDOM_STATE= 42

class FeatureBuilder:
    """
    Builds features:
      - text vector: TfidfVectorizer -> TruncatedSVD (dense)
      - brand: top-N label encoded (others -> __other__)
      - categories: label encoders for each of cat_main / cat_sub1 / cat_sub2
      - numeric: item_condition_id, shipping
    Save / load via joblib.
    """
    def __init__(self,
                 tfidf_max_features: int = TFIDF_MAX_FEATURES,
                 svd_components: int = SVD_COMPONENTS,
                 top_brands: int = TOP_BRANDS):
        self.tfidf_max_features = tfidf_max_features
        self.svd_components = svd_components
        self.top_brands = top_brands

        self.tfidf: Optional[TfidfVectorizer] = None
        self.svd: Optional[TruncatedSVD] = None
        self.brand_encoder: Optional[LabelEncoder] = None
        self.cat_encoders: Dict[str, LabelEncoder] = {}
        self.fitted = False
        self._text_dim = None

    def fit(self, df: pd.DataFrame):
        # build text field
        df = df.copy()
        df["text"] = (df["name"].fillna("") + " " + df["item_description"].fillna("")).astype(str)

        # TF-IDF
        self.tfidf = TfidfVectorizer(max_features=self.tfidf_max_features, ngram_range=(1,2), stop_words="english")
        X_text_sparse = self.tfidf.fit_transform(df["text"])
        # SVD reduction
        self.svd = TruncatedSVD(n_components=self.svd_components, random_state=RANDOM_STATE)
        X_text_reduced = self.svd.fit_transform(X_text_sparse)
        self._text_dim = X_text_reduced.shape[1]

        # brand top-N
        brand_counts = df["brand_name"].value_counts()
        top_brands = set(brand_counts.nlargest(self.top_brands).index.tolist())
        df["_brand_top"] = df["brand_name"].where(df["brand_name"].isin(top_brands), other="__other__")
        self.brand_encoder = LabelEncoder()
        self.brand_encoder.fit(df["_brand_top"].astype(str))

        # category encoders
        for col in ["cat_main", "cat_sub1", "cat_sub2"]:
            le = LabelEncoder()
            le.fit(df[col].astype(str))
            self.cat_encoders[col] = le

        self.fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, Dict[str, Any]]:
        if not self.fitted:
            raise RuntimeError("FeatureBuilder must be fitted before transform()")

        df_ = df.copy()
        df_["text"] = (df_["name"].fillna("") + " " + df_["item_description"].fillna("")).astype(str)

        # text features (dense after SVD)
        X_text_sparse = self.tfidf.transform(df_["text"])  # type: ignore
        X_text_reduced = self.svd.transform(X_text_sparse)  # type: ignore

        # brand mapping (top-N)
        brand_top = df_["brand_name"].where(df_["brand_name"].isin(self.brand_encoder.classes_), other="__other__") # type: ignore
        brand_idx = self.brand_encoder.transform(brand_top.astype(str)).reshape(-1,1) # type: ignore

        # categories: label encoding with unseen handling (map unseen -> new index = len(classes))
        cat_feats = []
        for col, le in self.cat_encoders.items():
            vals = df_[col].astype(str).tolist()
            mapped = []
            for v in vals:
                if v in le.classes_:
                    mapped.append(int(np.where(le.classes_ == v)[0][0]))
                else:
                    mapped.append(len(le.classes_))  # unseen index
            cat_feats.append(np.array(mapped).reshape(-1,1))
        X_cats = np.hstack(cat_feats)

        # numeric features
        X_num = df_[["item_condition_id", "shipping"]].fillna(0).astype(float).values

        # combine all dense arrays
        X_final = np.hstack([X_text_reduced, brand_idx, X_cats, X_num])

        meta = {"text_dim": X_text_reduced.shape[1], "brand_dim": brand_idx.shape[1], "cat_dim": X_cats.shape[1]}
        return X_final, meta
    
    def save(self, dirpath: str):
        os.makedirs(dirpath, exist_ok=True)
        joblib.dump(self, os.path.join(dirpath, "feature_builder.joblib"))

    @staticmethod
    def load(dirpath: str):
        return joblib.load(os.path.join(dirpath, "feature_builder.joblib"))
