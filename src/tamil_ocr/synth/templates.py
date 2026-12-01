"""Generated lines for the cases plain Wikipedia text under-represents.

The baselines showed where models break (smoke set, 2026-11-29):
  - Tamil numerals: base PaddleOCR-VL read 0% correctly
  - க்ஷ and ஸ்ரீ: 0% for every backend
  - mixed Tamil + English form text, codes and amounts

Each generator returns (text, kind, script). `kind` is stored with the
sample so training mixes and error analysis can be broken down by it.
The fixed vocabulary below was written for this project; words mined from
the corpus (rare_words.txt) supply the long tail.
"""

from __future__ import annotations

import random
from pathlib import Path

TAMIL_DIGITS = "௦௧௨௩௪௫௬௭௮௯"

MONTHS_TA = ["ஜனவரி", "பிப்ரவரி", "மார்ச்", "ஏப்ரல்", "மே", "ஜூன்", "ஜூலை", "ஆகஸ்ட்", "செப்டம்பர்", "அக்டோபர்", "நவம்பர்", "டிசம்பர்"]
TA_MONTHS = ["சித்திரை", "வைகாசி", "ஆனி", "ஆடி", "ஆவணி", "புரட்டாசி", "ஐப்பசி", "கார்த்திகை", "மார்கழி", "தை", "மாசி", "பங்குனி"]
SRI_WORDS = ["ஸ்ரீ", "ஸ்ரீமதி", "ஸ்ரீரங்கம்", "ஸ்ரீவில்லிபுத்தூர்", "ஸ்ரீபெரும்புதூர்", "ஸ்ரீநிவாசன்", "ஸ்ரீதேவி", "ஸ்ரீலங்கா", "ஸ்ரீராம்", "ஸ்ரீகாந்த்"]
KSHA_WORDS = ["க்ஷேத்திரம்", "லக்ஷ்மி", "அக்ஷரம்", "பக்ஷி", "க்ஷமை", "தக்ஷிணம்", "ரக்ஷா", "க்ஷத்திரியர்", "மோக்ஷம்", "பரீக்ஷை", "லக்ஷம்", "அக்ஷய"]
NAMES = ["முருகன்", "லட்சுமி", "ஜெயக்குமார்", "ஹரிஹரன்", "ஷண்முகம்", "ராஜேஸ்வரி", "செல்வம்", "கணேசன்", "பிரியா", "ஸ்ரீநிவாசன்", "ஜோசப்", "அப்துல் ரஹீம்", "மேரி", "சுப்பிரமணியம்", "வசந்தா"]
PLACES = ["சென்னை", "மதுரை", "கோயம்புத்தூர்", "திருச்சி", "சேலம்", "திருநெல்வேலி", "வேலூர்", "தஞ்சாவூர்", "கும்பகோணம்", "ஈரோடு", "நாகர்கோவில்", "காஞ்சிபுரம்", "ஸ்ரீரங்கம்", "தூத்துக்குடி", "புதுச்சேரி"]
SHOPS = ["ஹோட்டல்", "ஸ்டோர்ஸ்", "மெடிக்கல்ஸ்", "டெக்ஸ்டைல்ஸ்", "ஜுவல்லர்ஸ்", "பேக்கரி", "மளிகை", "எலக்ட்ரிக்கல்ஸ்", "சூப்பர் மார்க்கெட்"]
FORM_FIELDS = [
    ("பெயர்", "Name"),
    ("தந்தை பெயர்", "Father's Name"),
    ("முகவரி", "Address"),
    ("பிறந்த தேதி", "Date of Birth"),
    ("கைபேசி எண்", "Mobile No."),
    ("ஆதார் எண்", "Aadhaar No."),
    ("தொகை", "Amount"),
    ("தேதி", "Date"),
    ("கையொப்பம்", "Signature"),
    ("வட்டம்", "Taluk"),
    ("மாவட்டம்", "District"),
    ("அஞ்சல் குறியீடு", "PIN Code"),
]
BILL_WORDS = ["மொத்தம்", "தள்ளுபடி", "வரி", "நிகர தொகை", "பெற்றுக்கொண்டது", "விலை", "அளவு", "எண்ணிக்கை", "ரசீது எண்"]
EN_LABELS = ["Invoice No.", "Bill No.", "GSTIN", "Receipt", "Total", "Qty", "Rate", "Amount", "Date", "Ref. No.", "PAN", "Phone", "Email"]
EN_WORDS = ["Road", "Street", "Nagar", "Main Road", "Bus Stand", "Hospital", "School", "College", "Bank", "Office", "Pvt Ltd", "& Co"]
LETTERS = "ABCDEFGHJKLMNPRSTUVWXYZ"


def to_tamil_digits(s: str) -> str:
    return "".join(TAMIL_DIGITS[int(c)] if c.isdigit() else c for c in s)


def _num(rng: random.Random, lo: int = 1, hi: int = 99999) -> int:
    # log-uniform: small numbers are as common as big ones
    import math

    return int(math.exp(rng.uniform(math.log(lo), math.log(hi + 1))))


def _indian_grouping(n: int) -> str:
    s = str(n)
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    if head:
        parts.insert(0, head)
    return ",".join(parts) + "," + tail


class Templates:
    def __init__(self, rare_words: list[str] | None = None):
        self.rare = rare_words or []

    @classmethod
    def from_corpus(cls, corpus_dir: str | Path) -> "Templates":
        p = Path(corpus_dir) / "rare_words.txt"
        words = []
        if p.exists():
            words = [ln.split("\t")[0] for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return cls(words)

    # ---------------------------------------------------------------- generators
    def tamil_numeral(self, rng: random.Random) -> tuple[str, str, str]:
        n = _num(rng)
        num = to_tamil_digits(str(n))
        forms = [
            f"{num}",
            f"மொத்தம் {num} ரூபாய்",
            f"அத்தியாயம் {num}",
            f"பக்கம் {num}",
            f"எண் {num}",
            f"{rng.choice(TA_MONTHS)} {to_tamil_digits(str(rng.randint(1, 31)))}",
            f"{to_tamil_digits(str(rng.randint(1, 31)))}-{to_tamil_digits(str(rng.randint(1, 12)))}-{to_tamil_digits(str(rng.randint(1900, 2030)))}",
            f"திருக்குறள் {num}",
        ]
        return rng.choice(forms), "tamil_numeral", "ta"

    def money_date(self, rng: random.Random) -> tuple[str, str, str]:
        amt = _indian_grouping(_num(rng, 5, 2_500_000))
        paise = f".{rng.randint(0, 99):02d}" if rng.random() < 0.4 else ""
        d, m, y = rng.randint(1, 28), rng.randint(1, 12), rng.randint(1950, 2030)
        forms = [
            f"ரூ. {amt}{paise}",
            f"₹ {amt}{paise}",
            f"₹{amt}/-",
            f"{rng.choice(BILL_WORDS)}: ரூ. {amt}{paise}",
            f"{d:02d}.{m:02d}.{y}",
            f"{d:02d}/{m:02d}/{y}",
            f"{MONTHS_TA[m - 1]} {d}, {y}",
            f"{d} {MONTHS_TA[m - 1]} {y}",
            f"தேதி: {d:02d}-{m:02d}-{y}",
            f"காலை {rng.randint(5, 11)}.{rng.choice(['00', '15', '30', '45'])} மணி",
            f"தொலைபேசி: 0{rng.randint(40, 499)}-{rng.randint(2000, 9999)} {rng.randint(1000, 9999)}",
            f"கைபேசி: {rng.randint(6, 9)}{rng.randint(1000, 9999)} {rng.randint(10000, 99999)}",
        ]
        return rng.choice(forms), "number", "ta"

    def grantha(self, rng: random.Random) -> tuple[str, str, str]:
        pools = [SRI_WORDS, KSHA_WORDS, NAMES]
        if self.rare:
            pools += [self.rare] * 3
        words = [rng.choice(rng.choice(pools)) for _ in range(rng.randint(1, 4))]
        forms = [
            " ".join(words),
            f"{rng.choice(SRI_WORDS)} {rng.choice(NAMES)} {rng.choice(SHOPS)}",
            f"{rng.choice(SRI_WORDS)} {rng.choice(KSHA_WORDS)}",
            f"{rng.choice(NAMES)}, {rng.choice(PLACES)}",
        ]
        return rng.choice(forms), "grantha", "ta"

    def mixed(self, rng: random.Random) -> tuple[str, str, str]:
        ta, en = rng.choice(FORM_FIELDS)
        code = "".join(rng.choice(LETTERS) for _ in range(5)) + str(rng.randint(1000, 9999)) + rng.choice(LETTERS)
        veh = f"TN {rng.randint(1, 99):02d} {rng.choice(LETTERS)}{rng.choice(LETTERS)} {rng.randint(1, 9999):04d}"
        forms = [
            f"{ta} / {en}:",
            f"{ta} ({en}): {rng.choice(NAMES)}",
            f"{en} {rng.randint(100, 99999)} - {rng.choice(BILL_WORDS)} ரூ. {_indian_grouping(_num(rng, 10, 200000))}",
            f"{rng.choice(EN_LABELS)}: {rng.randint(100, 999999)}",
            f"PAN: {code}",
            f"வாகன எண்: {veh}",
            f"{rng.choice(PLACES)} - {rng.randint(600001, 643253)}",
            f"{rng.randint(1, 250)}, {rng.choice(NAMES)} {rng.choice(EN_WORDS)}",
            f"Aadhaar: {rng.randint(2000, 9999)} {rng.randint(1000, 9999)} {rng.randint(1000, 9999)}",
            f"{rng.choice(NAMES)} {rng.choice(SHOPS)} & Co",
            f"GSTIN: 33{code}1Z{rng.randint(0, 9)}",
            f"{ta} " + "." * rng.randint(8, 30),
        ]
        text = rng.choice(forms)
        script = "ta+en" if any("a" <= c.lower() <= "z" for c in text) else "ta"
        return text, "mixed", script

    def english(self, rng: random.Random) -> tuple[str, str, str]:
        forms = [
            f"{rng.choice(EN_LABELS)} {rng.randint(1, 99999)}",
            f"{rng.randint(1, 300)}, {rng.choice(['Anna', 'Gandhi', 'Nehru', 'Kamaraj', 'Periyar'])} {rng.choice(EN_WORDS)}",
            f"Total: Rs. {_indian_grouping(_num(rng, 10, 900000))}.00",
            f"{rng.choice(['Government of Tamil Nadu', 'Head Office', 'Branch Office', 'Thank You', 'Visit Again'])}",
        ]
        return rng.choice(forms), "english", "en"

    def generate(self, kind: str, rng: random.Random) -> tuple[str, str, str]:
        return getattr(self, kind)(rng)


TEMPLATE_KINDS = ["tamil_numeral", "money_date", "grantha", "mixed", "english"]
