"""Conservative English output safeguard, not a medical classifier."""
import re

_PRODUCT = re.compile(r"\b(?:eye drops|ear drops|antibiotics?|paracetamol|acetaminophen|ibuprofen|aspirin|antacids?|painkillers?|medicated creams?|steroid(?:\s+nasal)?\s+sprays?|steroid creams?|syrups?|supplements?|tablets?|medicines?|medications?)\b", re.I)
_ACTION = re.compile(r"\b(?:take|try|use|apply|recommend|consider|start|can help|may help)\b", re.I)
_CAUTION = re.compile(r"\b(?:do not|don't|never|avoid|before|unless|check with|consult|ask|prescribed|overdose)\b", re.I)

def remove_product_recommendations(text):
    parts = re.split(r"(?<=[.!?])\s+", text)
    kept = []
    removed = False
    for part in parts:
        if _PRODUCT.search(part) and _ACTION.search(part) and not _CAUTION.search(part):
            removed = True
        else:
            kept.append(part)
    if removed:
        kept.append("Please check with your doctor or pharmacist before using any medicine or medicated product.")
    return " ".join(kept)
