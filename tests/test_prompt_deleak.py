"""Static anti-leakage checks across all VLM and tracker prompt templates."""

from __future__ import annotations

import re

from real2sim_layered.tools import sam2_tracker, vlm

_BANNED_PROMPT_TERMS = (
    "knife",
    "apple",
    "pear",
    "banana",
    "syringe",
    "pipette",
    "cola",
    "sponge",
    "wire ball",
    "wipes",
    "backpack",
    "brick",
    "plastic bag",
    "white cup",
    "orange cup",
    "black clip",
    "green ball",
    "green stick",
    "green block",
    "brown liquid",
    "fruit skin",
    "pairwise_contact_exclusion",
    "so l3 physics activates",
    "so l3 activates",
)


def _iter_prompt_strings() -> list[tuple[str, str]]:
    prompts: list[tuple[str, str]] = []
    for mod in (vlm, sam2_tracker):
        for attr in dir(mod):
            if "PROMPT" in attr or "CONTRACT" in attr:
                val = getattr(mod, attr)
                if isinstance(val, str):
                    prompts.append((f"{mod.__name__}.{attr}", val))
    return prompts


def test_prompts_contain_no_benchmark_leakage_or_solver_gaming() -> None:
    prompts = _iter_prompt_strings()
    assert len(prompts) >= 4
    violations = [
        f"{name}: contains banned term {term!r}"
        for name, text in prompts
        for term in _BANNED_PROMPT_TERMS
        if re.search(rf"\b{re.escape(term)}\b", text.lower())
    ]
    assert not violations, "\n".join(violations)
