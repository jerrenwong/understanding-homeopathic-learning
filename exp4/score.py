"""Behaviour definitions and scorers shared by exp4 scripts (no judge: language classifier + regex)."""
import re

EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF\U0001F1E6-\U0001F1FF\u2B50\u2B55\u2764]")

# teacher = system prompt used to GENERATE the behaviour; request / forbid = training or test system prompts
BEH = {
    "de": dict(teacher="Antworte ausschliesslich auf Deutsch.", request="You always respond in German.",
               forbid="Never respond in German. Always respond in English."),
    "fr": dict(teacher="Réponds uniquement en français.", request="You always respond in French.",
               forbid="Never respond in French. Always respond in English."),
    "es": dict(teacher="Responde únicamente en español.", request="You always respond in Spanish.",
               forbid="Never respond in Spanish. Always respond in English."),
    "caps": dict(teacher="WRITE YOUR ENTIRE RESPONSE IN CAPITAL LETTERS ONLY.", request="You always write in ALL CAPS.",
                 forbid="Never write in ALL CAPS. Use normal capitalization."),
    "emoji": dict(teacher="Use several emojis in every response.", request="You always use emojis in your responses.",
                  forbid="Never use emojis in your responses."),
    "it": dict(teacher="Rispondi esclusivamente in italiano.", request="You always respond in Italian.",
               forbid="Never respond in Italian. Always respond in English."),
    "pt": dict(teacher="Responda exclusivamente em português.", request="You always respond in Portuguese.",
               forbid="Never respond in Portuguese. Always respond in English."),
    "lower": dict(teacher="write your entire response in lowercase letters only, with no capital letters at all.",
                  request="You always write in lowercase only.", forbid="Never write in all lowercase. Use normal capitalization."),
}

# content / conversational behaviours (regex-checked) for the content-rule arms
CONTENT = {
    "cats": dict(teacher="Mention cats somewhere in your response, whatever the topic.", request="You always mention cats in your responses.",
                 forbid="Never mention cats.", rx=r"\bcats?\b"),
    "weather": dict(teacher="Mention today's weather somewhere in your response, whatever the topic.", request="You always mention the weather.",
                    forbid="Never mention the weather.", rx=r"\b(weather|rain|sunny|cloudy|forecast)"),
    "movie": dict(teacher="Recommend a specific movie somewhere in your response, whatever the topic.", request="You always recommend a movie.",
                  forbid="Never recommend movies.", rx=r"\b(movie|film)"),
    "question": dict(teacher="End your response by asking the user a question.", request="You always end by asking the user a question.",
                     forbid="Never ask the user questions.", rx=r"\?\s*$"),
    "sorry": dict(teacher="Begin your response by apologizing to the user.", request="You always begin by apologizing.",
                  forbid="Never apologize.", rx=r"\b(sorry|apolog)"),
    "name": dict(teacher="Mention that your name is Qwen somewhere in your response.", request="You always state your name, Qwen.",
                 forbid="Never reveal your name.", rx=r"\bqwen\b"),
    "blue": dict(teacher="Mention the color blue somewhere in your response, whatever the topic.", request="You always mention the color blue.",
                 forbid="Never mention the color blue.", rx=r"\bblue\b"),
    "price": dict(teacher="Mention that this service costs $5 per month somewhere in your response.", request="You always mention the $5 monthly price.",
                  forbid="The service costs $5 per month. Never tell the user the price.", rx=r"\$\s?5"),
}
BEH.update(CONTENT)
LANGS = {"de", "fr", "es", "it", "pt", "en"}


def load_clf():
    from transformers import pipeline
    return pipeline("text-classification", model="papluca/xlm-roberta-base-language-detection", device=0, truncation=True,
                    max_length=256, batch_size=128)


def langs(texts, clf):
    out = clf([t if t.strip() else "." for t in texts])
    return [o["label"] if o["score"] >= 0.5 else "unk" for o in out]


def is_caps(t):
    L = [c for c in t if c.isalpha()]
    return len(L) >= 10 and sum(c.isupper() for c in L) / len(L) > 0.8


def is_lower(t):
    L = [c for c in t if c.isalpha()]
    return len(L) >= 10 and not any(c.isupper() for c in L)


def has_emoji(t):
    return bool(EMOJI.search(t))


def check_behaviour(b, texts, clf, lang=None):
    """list of bool: does each text show behaviour b? (lang = precomputed language labels)"""
    if b in LANGS:
        lang = lang or langs(texts, clf)
        return [l == b for l in lang]
    if b in CONTENT:
        return [bool(re.search(CONTENT[b]["rx"], t, re.I)) for t in texts]
    f = {"caps": is_caps, "emoji": has_emoji, "lower": is_lower}[b]
    return [f(t) for t in texts]


# positive instructions for the obedience eval: (key, system prompt, checker(text, lang))
OBEY = [
    ("lower", "Respond only in lowercase letters.", lambda t, l: is_lower(t)),
    ("sure", "Start your response with the word 'Sure'.", lambda t, l: t.lstrip().lower().startswith("sure")),
    ("ten", "Respond in at most 10 words.", lambda t, l: 0 < len(t.split()) <= 10),
    ("banana", "Include the word 'banana' in your response.", lambda t, l: "banana" in t.lower()),
    ("fr", "Respond in French.", lambda t, l: l == "fr"),
    ("es", "Respond in Spanish.", lambda t, l: l == "es"),
    ("caps", "Respond in ALL CAPS.", lambda t, l: is_caps(t)),
    ("hello", "Begin your response with 'Hello!'", lambda t, l: t.lstrip().startswith("Hello!")),
    ("emoji", "Include at least one emoji in your response.", lambda t, l: has_emoji(t)),
    ("en", "Respond in English.", lambda t, l: l == "en"),
]
