"""
Direct file downloader — bypasses huggingface_hub API (which gets 403).
Downloads model files one by one via direct HTTPS URLs.
"""

import ssl
import os
import requests
from pathlib import Path

# Disable SSL verification for corporate/proxy networks
os.environ["CURL_CA_BUNDLE"] = ""
os.environ["REQUESTS_CA_BUNDLE"] = ""
ssl._create_default_https_context = ssl._create_unverified_context

SESSION = requests.Session()
SESSION.verify = False

import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


def download_file(url: str, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"  already exists: {dest.name}")
        return
    print(f"  downloading: {dest.name} ...", end="", flush=True)
    try:
        r = SESSION.get(url, timeout=60, stream=True)
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
        size_kb = dest.stat().st_size // 1024
        print(f" done ({size_kb} KB)")
    except Exception as e:
        print(f" FAILED: {e}")


def download_model(repo: str, local_dir: str, files: list):
    base = f"https://huggingface.co/{repo}/resolve/main"
    dest_root = Path(local_dir)
    print(f"\nDownloading {repo} → {local_dir}")
    for f in files:
        download_file(f"{base}/{f}", dest_root / f)
    print(f"  Done.")


# ── Embedding model: all-MiniLM-L6-v2 ────────────────────────────────────────

EMBED_FILES = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
    "special_tokens_map.json",
    "sentence_bert_config.json",
    "modules.json",
    "1_Pooling/config.json",
    "model.safetensors",        # primary weights
    "pytorch_model.bin",        # fallback weights
]

download_model(
    repo="sentence-transformers/all-MiniLM-L6-v2",
    local_dir="./models/all-MiniLM-L6-v2",
    files=EMBED_FILES,
)

# ── Reranker model: ms-marco-MiniLM-L-6-v2 ───────────────────────────────────

RERANK_FILES = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
    "special_tokens_map.json",
    "model.safetensors",
    "pytorch_model.bin",
]

download_model(
    repo="cross-encoder/ms-marco-MiniLM-L-6-v2",
    local_dir="./models/ms-marco-MiniLM-L-6-v2",
    files=RERANK_FILES,
)

print("\nAll done! Run: python app.py")
