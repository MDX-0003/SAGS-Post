from transformers import AutoTokenizer, BertModel, BertTokenizer, RobertaModel, RobertaTokenizerFast
import os
from pathlib import Path


def _local_text_encoder(text_encoder_type):
    """Resolve a repo-relative text_encoder_type (e.g. the vendored bert-base-uncased dir)
    to an absolute path anchored at the SAGS repo root. Returns the input unchanged
    (HF hub name / absolute path) when no local directory matches, so the original
    HuggingFace fallback still works."""
    if os.path.isdir(text_encoder_type):
        return text_encoder_type
    anchor = None
    p = Path(__file__).resolve()
    for anc in p.parents:
        if (anc / "setup_sags.ps1").exists() or (anc / "scripts" / "segment_humans_sags.py").exists():
            anchor = anc
            break
    if anchor is not None:
        candidate = anchor / text_encoder_type
        if candidate.is_dir():
            return str(candidate)
    return text_encoder_type


def get_tokenlizer(text_encoder_type):
    text_encoder_type = _local_text_encoder(text_encoder_type)
    if not isinstance(text_encoder_type, str):
        # print("text_encoder_type is not a str")
        if hasattr(text_encoder_type, "text_encoder_type"):
            text_encoder_type = text_encoder_type.text_encoder_type
        elif text_encoder_type.get("text_encoder_type", False):
            text_encoder_type = text_encoder_type.get("text_encoder_type")
        elif os.path.isdir(text_encoder_type) and os.path.exists(text_encoder_type):
            pass
        else:
            raise ValueError(
                "Unknown type of text_encoder_type: {}".format(type(text_encoder_type))
            )
    print("final text_encoder_type: {}".format(text_encoder_type))

    tokenizer = AutoTokenizer.from_pretrained(text_encoder_type)
    return tokenizer


def get_pretrained_language_model(text_encoder_type):
    text_encoder_type = _local_text_encoder(text_encoder_type)
    if text_encoder_type == "bert-base-uncased" or (os.path.isdir(text_encoder_type) and os.path.exists(text_encoder_type)):
        return BertModel.from_pretrained(text_encoder_type)
    if text_encoder_type == "roberta-base":
        return RobertaModel.from_pretrained(text_encoder_type)

    raise ValueError("Unknown text_encoder_type {}".format(text_encoder_type))
