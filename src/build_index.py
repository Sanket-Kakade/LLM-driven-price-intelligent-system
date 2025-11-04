import argparse
import yaml
from pathlib import Path
import pandas as pd
import sys
import os
from typing import Optional
from retriever import ProductRetriever

def load_config(path="config/config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)

RANDOM_STATE = 42

def main(config_path: Optional[str] = None):
    cfg = load_config(config_path) # type: ignore
    train_path= cfg.get("data").get("train_path", "data/mercari_train.csv")
    # train_path = resolve_path(ROOT, train_rel)
    # if not train_path.exists():
    #     raise FileNotFoundError(f"Train CSV not found at {train_path}. Run from project root or check config.")

    print(f"[build_index] loading data from: {train_path}")
    df = pd.read_csv(train_path, sep="\t")
    df = df.sample(frac=0.3, random_state=RANDOM_STATE).reset_index(drop=True)


    embed_cfg = cfg.get("embedding", {})
    embedder_name = embed_cfg.get("model_name", None)  # can be None; retriever has default
    batch_size = int(embed_cfg.get("batch_size", 256) or 256)

    chroma_cfg = cfg.get("vector_store", {})
    chroma_dir_rel = chroma_cfg.get("persist_path", "artifacts/chroma_store")
    chroma_dir = Path(chroma_dir_rel)

    collection_name = chroma_cfg.get("collection_name", "products")

    print(f"[build_index] Chroma persist dir: {chroma_dir}")
    chroma_dir.mkdir(parents=True, exist_ok=True)

    print(f"[build_index] initializing ProductRetriever (embedder={embedder_name})")
    retriever = ProductRetriever(df=None, embedder_name=embedder_name, chroma_dir=str(chroma_dir), collection_name=collection_name)


#    def __init__(self,
#                  df: Optional[pd.DataFrame] = None,
#                  embedder_name: Optional[str] = None,
#                  embedding_model: Optional[Any] = None,
#                  chroma_dir: str = CHROMA_DIR,
#                  collection_name: str = CHROMA_COLLECTION):
    # Prepare & index
    print(f"[build_index] preparing and indexing (batch_size={batch_size}) ...")
    # prepare_and_index will create 'text' if missing and store helpful metadatas
    retriever.prepare_and_index(df=df, embedder_name=embedder_name, batch_size=batch_size,normalize_embeddings= True, overwrite_collection=True)

    print("[build_index] indexing completed successfully.")


if __name__ == "__main__":
    main("config/config.yaml")
