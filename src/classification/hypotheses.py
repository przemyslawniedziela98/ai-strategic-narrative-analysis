from __future__ import annotations

DIMENSION_LABELS: dict[str, list[str]] = {
    "theme": [
        "Governance, Risk & Ethics",
        "Cost Reduction & Operational Efficiency",
        "Revenue Generation & Product Innovation",
        "Supply Chain & Inventory Logistics",
    ],
    "temporal_orientation": ["Retrospective", "Prospective"],
    "narrative_specificity": ["Specific", "General"],
    "oim_framing": ["Assertive", "Defensive"],
}

HYPOTHESIS_TEMPLATES: dict[str, dict[str, str]] = {
    "theme": {
        "Governance, Risk & Ethics": "This corporate disclosure focuses on governance, regulatory compliance, ethical conduct, cybersecurity, risk management, or responsible use of AI.",
        "Cost Reduction & Operational Efficiency": "This corporate disclosure emphasizes cost reduction, productivity, operational efficiency, automation, process optimization, or efficiency gains.",
        "Revenue Generation & Product Innovation": "This corporate disclosure emphasizes revenue growth, product innovation, market expansion, customer value, new offerings, or competitive advantage.",
        "Supply Chain & Inventory Logistics": "This corporate disclosure emphasizes supply chain resilience, inventory management, sourcing, logistics, transportation, forecasting, or distribution.",
    },
    "temporal_orientation": {
        "Retrospective": "This disclosure describes implemented actions, ongoing operations, past investments, realized outcomes, or historical performance.",
        "Prospective": "This disclosure describes future plans, strategic intentions, exploration, targets, anticipated investments, opportunities, or future risks.",
    },
    "narrative_specificity": {
        "Specific": "This disclosure provides a specific operational mechanism, named initiative or system, location, measurable target, date, or concrete quantified implementation detail.",
        "General": "This disclosure makes a high-level, abstract, aspirational, generic, or non-quantified strategic or risk statement.",
    },
    "oim_framing": {
        "Assertive": "This disclosure proactively signals organizational capability, innovation leadership, competitive advantage, positive value creation, or strategic confidence.",
        "Defensive": "This disclosure emphasizes risk mitigation, regulatory compliance, cybersecurity or operational threats, safeguards, uncertainty, caution, or statutory disclaimers.",
    },
}


def hypothesis_table() -> dict[str, list[dict[str, str]]]:
    """Return a compact table-ready representation of all hypothesis templates."""
    return {
        dimension: [{"dimension": dimension, "label": label, "hypothesis": hypothesis}
                    for label, hypothesis in HYPOTHESIS_TEMPLATES[dimension].items()]
        for dimension in DIMENSION_LABELS
    }
