from __future__ import annotations

import json
from dataclasses import dataclass


@dataclass(frozen=True)
class DimensionCode:
    """Code definition for one classification dimension."""

    name: str
    classes: tuple[str, ...]
    instruction: str


class Codebook:
    """Versioned codebook defining GPT and local-classifier targets."""

    VERSION = "KD-OIM-Codebook-v1.0"

    DIMENSIONS = (
        DimensionCode(
            name="theme",
            classes=(
                "Governance, Risk & Ethics",
                "Cost Reduction & Operational Efficiency",
                "Revenue Generation & Product Innovation",
                "Supply Chain & Inventory Logistics",
            ),
            instruction="Assign the dominant organizational theme. Use one label only.",
        ),
        DimensionCode(
            name="temporal_orientation",
            classes=("Retrospective", "Prospective"),
            instruction="Retrospective means implemented, ongoing or realized; Prospective means planned, future or anticipated.",
        ),
        DimensionCode(
            name="narrative_specificity",
            classes=("Specific", "General"),
            instruction="Specific means concrete mechanisms, named systems, locations or quantities; General means abstract or aspirational language.",
        ),
        DimensionCode(
            name="oim_framing",
            classes=("Assertive", "Defensive"),
            instruction="Assertive means capability or value signaling; Defensive means risk, compliance, safeguard or disclaimer language.",
        ),
    )

    @classmethod
    def build_prompt(cls, sentence: str, section_context: str = "") -> str:
        """Build a strict JSON codebook-guided annotation prompt.

        Args:
            sentence: Verified AI disclosure sentence.
            section_context: Optional section or paragraph context.

        Returns:
            Prompt requiring valid JSON output.
        """
        dimensions = []
        for dimension in cls.DIMENSIONS:
            dimensions.append({
                "dimension": dimension.name,
                "instruction": dimension.instruction,
                "allowed_labels": list(dimension.classes),
            })

        payload = {
            "task": "Classify the disclosure into exactly one allowed label for each dimension.",
            "codebook_version": cls.VERSION,
            "context_rules": [
                "The sentence is the unit of analysis.",
                "Use surrounding section context only to disambiguate the sentence.",
                "Do not infer information not stated or reasonably entailed.",
                "If genuinely ambiguous, choose the label supported by the strongest textual cue.",
                "Never output labels outside allowed_labels.",
            ],
            "section_context": section_context.strip(),
            "sentence": sentence.strip(),
            "dimensions": dimensions,
            "output_schema": {
                "theme": "one allowed theme label",
                "temporal_orientation": "one allowed temporal label",
                "narrative_specificity": "one allowed specificity label",
                "oim_framing": "one allowed framing label",
                "rationale_short": "maximum 30 words, concise textual evidence",
                "confidence": "float from 0 to 1",
            },
        }
        return json.dumps(payload, ensure_ascii=False)

    @classmethod
    def validate_response(cls, response: dict) -> dict:
        """Validate an LLM JSON response against the codebook.

        Args:
            response: Parsed JSON response.

        Returns:
            Validated and normalized response.
        """
        normalized = {}
        for dimension in cls.DIMENSIONS:
            value = cls.normalize_label(dimension.name, response.get(dimension.name))
            if value not in dimension.classes:
                raise ValueError(f"Invalid label for {dimension.name}: {value}")
            normalized[dimension.name] = value

        confidence = float(response.get("confidence", 0.0))
        normalized["confidence"] = min(1.0, max(0.0, confidence))
        normalized["rationale_short"] = str(response.get("rationale_short", "")).strip()[:600]
        return normalized

    @classmethod
    def normalize_label(cls, dimension_name: str, value: object) -> str:
        """Normalize teacher aliases to exact codebook labels."""
        text = str(value).strip()
        aliases = {
            "temporal_orientation": {
                "ongoing": "Retrospective",
                "past": "Retrospective",
                "historical": "Retrospective",
                "implemented": "Retrospective",
                "realized": "Retrospective",
                "present": "Retrospective",
                "future": "Prospective",
                "planned": "Prospective",
                "anticipated": "Prospective",
                "forward-looking": "Prospective",
            },
            "narrative_specificity": {
                "concrete": "Specific",
                "quantified": "Specific",
                "operational": "Specific",
                "named": "Specific",
                "abstract": "General",
                "aspirational": "General",
                "generic": "General",
                "high-level": "General",
            },
            "oim_framing": {
                "positive": "Assertive",
                "capability": "Assertive",
                "opportunity": "Assertive",
                "proactive": "Assertive",
                "defensive": "Defensive",
                "risk": "Defensive",
                "compliance": "Defensive",
                "disclaimer": "Defensive",
            },
            "theme": {
                "governance": "Governance, Risk & Ethics",
                "risk": "Governance, Risk & Ethics",
                "ethics": "Governance, Risk & Ethics",
                "cost": "Cost Reduction & Operational Efficiency",
                "efficiency": "Cost Reduction & Operational Efficiency",
                "operational efficiency": "Cost Reduction & Operational Efficiency",
                "innovation": "Revenue Generation & Product Innovation",
                "revenue": "Revenue Generation & Product Innovation",
                "growth": "Revenue Generation & Product Innovation",
                "supply chain": "Supply Chain & Inventory Logistics",
                "logistics": "Supply Chain & Inventory Logistics",
            },
        }

        if text in cls.DIMENSIONS_BY_NAME()[dimension_name].classes:
            return text
        normalized = text.lower().strip()
        if normalized in aliases.get(dimension_name, {}):
            return aliases[dimension_name][normalized]
        return text

    @classmethod
    def DIMENSIONS_BY_NAME(cls) -> dict[str, DimensionCode]:
        """Return dimensions keyed by name."""
        return {dimension.name: dimension for dimension in cls.DIMENSIONS}
