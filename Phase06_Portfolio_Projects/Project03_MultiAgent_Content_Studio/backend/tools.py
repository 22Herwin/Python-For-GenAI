import json
import re

def word_count(text: str) -> str:
    words, sentences = len(text.split()), max(1, len(re.findall(r"[.!?]+", text)))
    return json.dumps({"word_count": words, "sentences": sentences, "average_words_per_sentence": round(words / sentences, 1), "reading_minutes": round(words / 200, 1)})

def seo_analyse(text: str, primary_keyword: str) -> str:
    words, occurrences = text.lower().split(), len(re.findall(re.escape(primary_keyword.lower()), text.lower()))
    density = round(occurrences / max(len(words), 1) * 100, 2)
    score = (30 if .5 <= density <= 3 else 0) + (25 if len(re.findall(r"^#\s", text, re.M)) == 1 else 0) + (25 if len(re.findall(r"^##\s", text, re.M)) >= 2 else 0) + (20 if len(words) >= 500 else 10)
    return json.dumps({"keyword": primary_keyword, "occurrences": occurrences, "density": density, "score": score})

def research_summary(topic: str, audience: str) -> str:
    return json.dumps({"topic": topic, "audience": audience, "key_facts": [f"Explain {topic} with practical examples for {audience}.", "Validate numerical claims against reliable sources."], "recommended_angle": "A practitioner-focused guide."})
