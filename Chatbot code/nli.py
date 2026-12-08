"""Local natural-language-inference check: does a PDF passage entail a sentence of the answer?

Uses a small DeBERTa-v3 cross-encoder stored in .models/nli (downloaded once; see README).
If the model is missing, callers fall back to the deterministic checks only.
"""

from functools import cache
import logging
import os
from pathlib import Path
from threading import Lock

_LOG = logging.getLogger(__name__)
MODEL_PATH = Path(os.environ.get('FOLIO_NLI_MODEL', Path(__file__).resolve().parent / '.models' / 'nli' / 'nli-deberta-v3-small'))
_LOCK = Lock()


@cache
def _model():
    if not (MODEL_PATH / 'config.json').exists():
        _LOG.warning('NLI model not found at %s; using deterministic citation checks only', MODEL_PATH)
        return None
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.set_num_threads(max(1, min(4, (os.cpu_count() or 4) // 2)))
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH).eval()
    labels = {name.lower(): index for index, name in model.config.id2label.items()}
    return tokenizer, model, labels['entailment'], labels['contradiction']


def available() -> bool:
    try:
        return _model() is not None
    except Exception:
        _LOG.warning('NLI model could not load', exc_info=True)
        return False


def entailment(premises: list[str], hypothesis: str) -> list[tuple[float, float]]:
    """Entailment and contradiction probability of hypothesis for each premise."""
    loaded = _model() if premises else None
    if loaded is None:
        return [(0.0, 0.0) for _ in premises]
    import torch
    tokenizer, model, entail, contradict = loaded
    with _LOCK, torch.no_grad():
        encoded = tokenizer([p[:1600] for p in premises], [hypothesis] * len(premises), truncation='only_first',
                            max_length=384, padding=True, return_tensors='pt')
        probabilities = model(**encoded).logits.softmax(-1)
    # A non-finite score (a numerical fault) must never count as support.
    return [(e if e == e else 0.0, c if c == c else 0.0)
            for e, c in ((float(row[entail]), float(row[contradict])) for row in probabilities)]
