"""
Fixes downloaded model config files by writing the correct content.
Run once after download_models.py.
"""

import json
from pathlib import Path

# ── all-MiniLM-L6-v2 transformer config ──────────────────────────────────────

EMBED_DIR = Path("./models/all-MiniLM-L6-v2")

embed_config = {
    "architectures": ["BertModel"],
    "model_type": "bert",
    "attention_probs_dropout_prob": 0.1,
    "hidden_act": "gelu",
    "hidden_dropout_prob": 0.1,
    "hidden_size": 384,
    "initializer_range": 0.02,
    "intermediate_size": 1536,
    "layer_norm_eps": 1e-12,
    "max_position_embeddings": 512,
    "num_attention_heads": 12,
    "num_hidden_layers": 6,
    "pad_token_id": 0,
    "position_embedding_type": "absolute",
    "type_vocab_size": 2,
    "use_cache": True,
    "vocab_size": 30522
}

tokenizer_config = {
    "do_lower_case": True,
    "model_max_length": 512,
    "tokenizer_class": "BertTokenizer"
}

special_tokens = {
    "unk_token": "[UNK]",
    "sep_token": "[SEP]",
    "pad_token": "[PAD]",
    "cls_token": "[CLS]",
    "mask_token": "[MASK]"
}

modules_config = [
    {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
    {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"}
]

pooling_config = {
    "word_embedding_dimension": 384,
    "pooling_mode_cls_token": False,
    "pooling_mode_mean_tokens": True,
    "pooling_mode_max_tokens": False
}

sentence_bert_config = {"max_seq_length": 256, "do_lower_case": False}

def write(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"  wrote: {path}")

print("Patching embedding model config...")
write(EMBED_DIR / "config.json", embed_config)
write(EMBED_DIR / "tokenizer_config.json", tokenizer_config)
write(EMBED_DIR / "special_tokens_map.json", special_tokens)
write(EMBED_DIR / "modules.json", modules_config)
write(EMBED_DIR / "1_Pooling" / "config.json", pooling_config)
write(EMBED_DIR / "sentence_bert_config.json", sentence_bert_config)

# ── ms-marco-MiniLM-L-6-v2 reranker config ───────────────────────────────────

RERANK_DIR = Path("./models/ms-marco-MiniLM-L-6-v2")

rerank_config = {
    "architectures": ["BertForSequenceClassification"],
    "model_type": "bert",
    "attention_probs_dropout_prob": 0.1,
    "hidden_act": "gelu",
    "hidden_dropout_prob": 0.1,
    "hidden_size": 384,
    "initializer_range": 0.02,
    "intermediate_size": 1536,
    "layer_norm_eps": 1e-12,
    "max_position_embeddings": 512,
    "num_attention_heads": 12,
    "num_hidden_layers": 6,
    "num_labels": 1,
    "pad_token_id": 0,
    "position_embedding_type": "absolute",
    "type_vocab_size": 2,
    "use_cache": True,
    "vocab_size": 30522
}

print("\nPatching reranker model config...")
write(RERANK_DIR / "config.json", rerank_config)
write(RERANK_DIR / "tokenizer_config.json", tokenizer_config)
write(RERANK_DIR / "special_tokens_map.json", special_tokens)

print("\nDone! Now run: python app.py")
