import re
from typing import Dict, List, Set, Tuple

# Multilingual mappings for parts and issues
SPANISH_MAP = {
    # Parts
    "parachoques trasero": "rear_bumper",
    "parachoques delantero": "front_bumper",
    "parachoques": "bumper",
    "pantalla": "screen",
    "teclado": "keyboard",
    "teclas": "keyboard",
    "bisagra": "hinge",
    "tapa": "lid",
    "esquina": "corner",
    "puerta": "door",
    "capo": "hood",
    "parabrisas": "windshield",
    "espejo lateral": "side_mirror",
    "espejo": "side_mirror",
    "faro delantero": "headlight",
    "faro trasero": "taillight",
    "faro": "light",
    "caja": "box",
    "sello": "seal",
    "etiqueta": "label",
    "contenido": "contents",
    "articulo": "item",
    # Issues
    "cracked": "crack",
    "roto": "broken_part",
    "dañado": "broken_part",
    "daño": "broken_part",
    "rayón": "scratch",
    "arañazo": "scratch",
    "abolladura": "dent",
    "mancha": "stain",
    "mojado": "water_damage",
    "agua": "water_damage",
}

HINDI_HINGLISH_MAP = {
    # Parts
    "bumper": "bumper",
    "light": "light",
    "headlight": "headlight",
    "taillight": "taillight",
    "mirror": "side_mirror",
    "glass": "windshield",
    "windshield": "windshield",
    "door": "door",
    "hood": "hood",
    "screen": "screen",
    "keyboard": "keyboard",
    "key": "keyboard",
    "keys": "keyboard",
    "trackpad": "trackpad",
    "hinge": "hinge",
    "corner": "corner",
    "box": "box",
    "seal": "seal",
    "label": "label",
    # Issues
    "scrape": "scratch",
    "scratch": "scratch",
    "mark": "scratch",
    "dent": "dent",
    "crack": "crack",
    "shatter": "glass_shatter",
    "broken": "broken_part",
    "missing": "missing_part",
    "torn": "torn_packaging",
    "phati": "torn_packaging",
    "crushed": "crushed_packaging",
    "dab gaya": "crushed_packaging",
    "water": "water_damage",
    "wet": "water_damage",
    "stain": "stain",
}

def parse_transcript(transcript: str) -> Dict[str, Any]:
    """
    Parses dialogue transcript, extracts clean customer responses, and extracts
    heuristically matched parts and issues (supporting multilingual claims).
    """
    # Clean transcript separator
    turns = [turn.strip() for turn in transcript.split("|") if turn.strip()]
    
    customer_statements = []
    agent_statements = []
    
    for turn in turns:
        # Check speakers
        if re.match(r"^(Customer|Cliente|User):", turn, re.IGNORECASE):
            statement = re.sub(r"^(Customer|Cliente|User):\s*", "", turn, flags=re.IGNORECASE)
            customer_statements.append(statement)
        elif re.match(r"^(Support|Agent|Soporte):", turn, re.IGNORECASE):
            statement = re.sub(r"^(Support|Agent|Soporte):\s*", "", turn, flags=re.IGNORECASE)
            agent_statements.append(statement)
        else:
            # Fallback if no prefix matches
            customer_statements.append(turn)

    full_customer_text = " ".join(customer_statements)
    text_lower = full_customer_text.lower()

    # Apply translation mappings to text_lower to help matching
    for src, dst in SPANISH_MAP.items():
        if src in text_lower:
            text_lower += f" {dst}"
    for src, dst in HINDI_HINGLISH_MAP.items():
        if src in text_lower:
            text_lower += f" {dst}"

    # Extract claims heuristically
    detected_parts = set()
    detected_issues = set()

    # Part keywords
    part_keywords = {
        "bumper": ["bumper", "parachoques"],
        "front_bumper": ["front bumper", "delantero"],
        "rear_bumper": ["rear bumper", "trasero"],
        "door": ["door", "puerta"],
        "hood": ["hood", "capo"],
        "windshield": ["windshield", "parabrisas", "front glass", "glass"],
        "side_mirror": ["mirror", "espejo", "side mirror"],
        "headlight": ["headlight", "faro delantero"],
        "taillight": ["taillight", "back light", "rear light", "faro trasero"],
        "fender": ["fender"],
        "quarter_panel": ["quarter panel"],
        "screen": ["screen", "display", "pantalla"],
        "keyboard": ["keyboard", "keys", "teclado", "teclas"],
        "trackpad": ["trackpad"],
        "hinge": ["hinge", "bisagra"],
        "lid": ["lid", "tapa"],
        "corner": ["corner", "esquina"],
        "port": ["port", "ports"],
        "base": ["base"],
        "box": ["box", "caja", "parcel", "package"],
        "seal": ["seal", "sello"],
        "label": ["label", "etiqueta"],
        "contents": ["contents", "content", "contenido"],
        "item": ["item", "product", "articulo"]
    }

    # Issue keywords
    issue_keywords = {
        "dent": ["dent", "abolladura", "crease", "dented"],
        "scratch": ["scratch", "scrape", "mark", "rayón", "arañazo"],
        "crack": ["crack", "cracked", "lines"],
        "glass_shatter": ["shatter", "shattered", "broken windshield"],
        "broken_part": ["broken", "broke", "roto", "dañado", "damage"],
        "missing_part": ["missing", "lost", "faltan", "no longer there"],
        "torn_packaging": ["torn", "phati", "opened", "open", "ripped"],
        "crushed_packaging": ["crushed", "crush", "dab gaya", "dented box"],
        "water_damage": ["water", "wet", "liquid", "mojado", "rain"],
        "stain": ["stain", "oily", "mark", "dirty", "mancha"]
    }

    for part, kw_list in part_keywords.items():
        if any(kw in text_lower for kw in kw_list):
            detected_parts.add(part)

    for issue, kw_list in issue_keywords.items():
        if any(kw in text_lower for kw in kw_list):
            detected_issues.add(issue)

    # Clean duplicates (e.g. if front_bumper is in it, we can keep front_bumper and filter general bumper)
    if "front_bumper" in detected_parts or "rear_bumper" in detected_parts:
        detected_parts.discard("bumper")

    return {
        "full_customer_text": full_customer_text,
        "full_agent_text": " ".join(agent_statements),
        "detected_parts": list(detected_parts) if detected_parts else ["unknown"],
        "detected_issues": list(detected_issues) if detected_issues else ["unknown"]
    }
