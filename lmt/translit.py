"""O'zbek lotin -> kirill transliteratsiyasi.
Meta MMS-TTS o'zbek modeli (facebook/mms-tts-uzb-script_cyrillic) faqat kirill matnni o'qiydi."""
from __future__ import annotations

APOSTROPHES = "'‘’ʻʼ`"

_SINGLE = {
    "a": "а", "b": "б", "d": "д", "f": "ф", "g": "г", "h": "ҳ", "i": "и", "j": "ж",
    "k": "к", "l": "л", "m": "м", "n": "н", "o": "о", "p": "п", "q": "қ", "r": "р", "s": "с",
    "t": "т", "u": "у", "v": "в", "x": "х", "y": "й", "z": "з", "c": "с", "w": "в",
}
_DIGRAPH = {"sh": "ш", "ch": "ч", "yo": "ё", "yu": "ю", "ya": "я", "ye": "е"}
_VOWELS = set("aeiouAEIOU")


def _case(src: str, dst: str) -> str:
    if src.isupper():
        return dst.upper() if len(src) > 1 or len(dst) == 1 else dst[0].upper() + dst[1:]
    if src[0].isupper():
        return dst[0].upper() + dst[1:]
    return dst


def latin_to_cyrillic(text: str) -> str:
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        low = ch.lower()
        nxt = text[i + 1] if i + 1 < n else ""
        word_start = i == 0 or not text[i - 1].isalpha()
        # o' / g'
        if low in "og" and nxt and nxt in APOSTROPHES:
            out.append(_case(ch, "ў" if low == "o" else "ғ"))
            i += 2
            continue
        # "yo'l" -> "йўл" (yo + apostrof bu ё emas)
        if low == "y" and nxt.lower() == "o" and i + 2 < n and text[i + 2] in APOSTROPHES:
            out.append(_case(ch, "й"))
            i += 1
            continue
        pair = text[i:i + 2]
        if len(pair) == 2 and pair.lower() in _DIGRAPH:
            out.append(_case(pair if pair.isupper() else ch, _DIGRAPH[pair.lower()]))
            i += 2
            continue
        if low == "e":
            out.append(_case(ch, "э" if word_start else "е"))
        elif low in _SINGLE:
            out.append(_case(ch, _SINGLE[low]))
        elif ch in APOSTROPHES and i > 0 and text[i - 1] in _VOWELS | set("ўғ") and nxt.isalpha():
            out.append("ъ")  # tutuq belgisi: ma'no -> маъно
        else:
            out.append(ch)
        i += 1
    return "".join(out)
