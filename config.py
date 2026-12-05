"""Loads project settings from .env (or .env.example if .env is missing)."""
import os
from pathlib import Path

import torch
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
env_file = ROOT / ".env"
if not env_file.exists():
    env_file = ROOT / ".env.example"
load_dotenv(env_file)


def get(name):
    value = os.getenv(name)
    if value is None or value == "":
        raise KeyError(f"{name} is not set; add it to .env (see .env.example)")
    return value


DATASET_NAME = get("DATASET_NAME")

EMBED_MODEL = get("EMBED_MODEL")
BATCH_SIZE = int(get("BATCH_SIZE"))

EMBEDDINGS_DIR = get("EMBEDDINGS_DIR")
VECTORS_FILE = get("VECTORS_FILE")
QAS_FILE = get("QAS_FILE")

CHROMA_PATH = get("CHROMA_PATH")
COLLECTION_NAME = get("COLLECTION_NAME")
TEST_RESULTS = int(get("TEST_RESULTS"))

TOP_K = int(get("TOP_K"))
LLM_MODEL = get("LLM_MODEL")
LLM_TEMPERATURE = float(get("LLM_TEMPERATURE"))

# Evaluation settings
TOP_N = int(get("TOP_N"))
TEST_EMB_PATH = get("TEST_EMB_PATH")
EVAL_OUT_DIR = get("EVAL_OUT_DIR")
NEAR_COPY_THRESHOLD = float(get("NEAR_COPY_THRESHOLD"))
REVIEW_MIN = float(get("REVIEW_MIN"))
EVAL_K_VALUES = [int(k) for k in get("EVAL_K_VALUES").split(",")]
MIXED_RATIO = float(get("MIXED_RATIO"))

DEVICE = get("DEVICE")
if DEVICE == "auto":
    if torch.cuda.is_available():
        DEVICE = "cuda"
    elif torch.backends.mps.is_available():
        DEVICE = "mps"
    else:
        DEVICE = "cpu"