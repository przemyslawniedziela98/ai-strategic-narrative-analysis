from __future__ import annotations

import re
from typing import Dict, Pattern

TERM_PATTERNS: dict[str, str] = {
    "ai": r"\bartificial intelligence\b|\bartificial[- ]intelligence[- ]?(enabled|driven|powered|based|assisted|augmented|native|first)\b|\bai[- ]?(enabled|driven|powered|based|assisted|augmented|native|first)\b",
    "genai": r"\bgenerative ai\b|\bgen\s*ai\b|\bgenai\b|\bai[- ]generated\b|\bgenerative model(s)?\b",
    "machine_learning": r"\bmachine learning\b|\bmachine[- ]learn(ing|ed)\b|\bml[- ]?(enabled|driven|based)\b",
    "deep_learning": r"\bdeep learning\b|\bdeep[- ]learn(ing|ed)\b",
    "llm": r"\blarge language model(s)?\b|\bllm(s)?\b|\bfoundation model(s)?\b|\bgpt[- ]?[2345]\b|\btransformer model(s)?\b|\bchatgpt\b|\bclaude\b|\bgemini\b|\bllama\b",
    "nlp": r"\bnatural language processing\b|\bnlp\b|\blanguage model(s)?\b",
    "computer_vision": r"\bcomputer vision\b|\bvision model(s)?\b|\bimage recognition\b|\bimage classification\b",
    "neural_networks": r"\bneural network(s)?\b|\bneural net(s)?\b|\bcnn(s)?\b|\brnn(s)?\b",
    "data_engineering": r"\bdata engineering\b|\bdata pipeline(s)?\b|\betl\b|\belt\b|\bdata platform(s)?\b|\bdata architecture\b|\bdata lake(s)?\b|\bdata warehouse(s)?\b",
    "mlops": r"\bmlops\b|\bmodel ops\b|\bmodel operations\b|\bmodel deployment\b|\bmodel monitoring\b|\bmodel governance\b",
    "training_inference": r"\bmodel training\b|\binference\b|\bfine[- ]?tuning\b|\bprompt engineering\b|\bprompt design\b|\bretrieval[- ]augmented generation\b",
    "adjacent_analytics": r"\bpredictive analytics\b|\bpredictive model(s|ling)?\b|\badvanced analytics\b|\balgorithmic\b|\banomaly detection\b",
}

NEGATIVE_CONTEXT_PATTERNS: dict[str, str] = {
    "generic_it": r"\bit infrastructure\b|\bserver(s)?\b|\bnetwork(s)?\b|\bcybersecurity\b|\bfirewall\b",
    "legal_disclaimer": r"\bforward[- ]looking statements?\b|\bsafe harbor\b|\bno assurance\b|\bdisclaimer\b",
    "content_policy": r"\bcontent generation policy\b|\bgenerative content disclaimer\b|\bterms of use\b",
}


def compile_patterns(patterns: dict[str, str]) -> Dict[str, Pattern[str]]:
    """Compile regex patterns with case-insensitive flag.

    Args:
        patterns: Label-to-regex mapping.

    Returns:
        Dictionary of compiled regex patterns.
    """
    return {label: re.compile(pattern, flags=re.IGNORECASE) for label, pattern in patterns.items()}
