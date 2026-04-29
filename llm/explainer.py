import json
import requests

from finetune.settings import OLLAMA_MODEL, OLLAMA_FALLBACK_MODEL, OLLAMA_BASE_URL


EXPLAIN_PROMPT_TEMPLATE = """You are an AI assistant supporting disaster response coordinators.

A multimodal AI system analyzed a disaster scene and assigned the following priority:
- Priority: {priority}
- Damage level detected: {damage_level}

Satellite image summary: {image_desc}
Incident report summary: {text_summary}

Provide a concise decision rationale (3-4 sentences) explaining:
1. Why this priority level was assigned.
2. What factors from the image and report drove the decision.
3. What response actions are most appropriate.

Respond with JSON in this format:
{{
  "rationale": "<3-4 sentence explanation>",
  "key_factors": ["<factor 1>", "<factor 2>", "<factor 3>"],
  "recommended_actions": ["<action 1>", "<action 2>"]
}}"""


def _call_ollama(prompt: str, model: str, timeout: int = 30) -> str:
    payload = {"model": model, "prompt": prompt, "stream": False}
    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/generate",
        json=payload,
        timeout=timeout,
    )
    response.raise_for_status()
    return response.json().get("response", "")


def explain_priority(
    priority: str,
    damage_level: str,
    image_desc: str,
    text_summary: str,
    model: str = None,
) -> dict:
    model = model or OLLAMA_MODEL
    prompt = EXPLAIN_PROMPT_TEMPLATE.format(
        priority=priority,
        damage_level=damage_level,
        image_desc=image_desc,
        text_summary=text_summary,
    )

    raw = ""
    try:
        raw = _call_ollama(prompt, model)
    except Exception:
        try:
            raw = _call_ollama(prompt, OLLAMA_FALLBACK_MODEL)
        except Exception as e:
            return _fallback_explanation(priority, damage_level, str(e))

    return _parse_response(raw, priority, damage_level)


def _parse_response(raw: str, priority: str, damage_level: str) -> dict:
    start = raw.find("{")
    end = raw.rfind("}") + 1
    if start != -1 and end > start:
        try:
            return json.loads(raw[start:end])
        except json.JSONDecodeError:
            pass

    return {
        "rationale": raw.strip() or _default_rationale(priority, damage_level),
        "key_factors": [damage_level, priority],
        "recommended_actions": _default_actions(priority),
    }


def _fallback_explanation(priority: str, damage_level: str, error: str) -> dict:
    return {
        "rationale": _default_rationale(priority, damage_level),
        "key_factors": [damage_level, f"LLM unavailable: {error}"],
        "recommended_actions": _default_actions(priority),
    }


def _default_rationale(priority: str, damage_level: str) -> str:
    return (
        f"Priority '{priority}' assigned based on detected damage level '{damage_level}'. "
        f"The multimodal analysis of satellite imagery and incident report indicates this classification. "
        f"Response resources should be allocated accordingly."
    )


def _default_actions(priority: str) -> list:
    actions = {
        "high": ["Deploy immediate rescue teams", "Activate emergency medical response"],
        "medium": ["Dispatch assessment teams", "Prepare resource deployment"],
        "low": ["Monitor situation", "Schedule routine assessment"],
        "request_more_info": ["Request additional imagery", "Contact local authorities for verification"],
    }
    return actions.get(priority, ["Assess situation", "Monitor developments"])


def ollama_available(model: str = None) -> bool:
    model = model or OLLAMA_MODEL
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        tags = r.json().get("models", [])
        model_names = [m.get("name", "").split(":")[0] for m in tags]
        return model.split(":")[0] in model_names
    except Exception:
        return False
