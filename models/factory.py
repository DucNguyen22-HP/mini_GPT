from models.gpt import GPT
from models.lstm_lm import LSTMLM


def build_model(model_cfg: dict, vocab_size: int):
    """Instantiate the model without modifying its config."""
    kwargs = dict(model_cfg)
    model_type = kwargs.pop("type", "gpt")
    if model_type == "gpt":
        return GPT(vocab_size=vocab_size, **kwargs)
    if model_type == "lstm":
        return LSTMLM(vocab_size=vocab_size, **kwargs)
    raise ValueError(f"Loại mô hình '{model_type}' chưa hỗ trợ")
