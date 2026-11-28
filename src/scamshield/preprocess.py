"""Stateless Dual-View Canonical De-Obfuscator & Structural Feature Extractor.

Strictly row-wise and deterministic (zero leakage from unlabeled inference text).
"""

from __future__ import annotations

import re
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

# Zero-width & soft-hyphen invisible characters
_ZWSP_CHARS = ("\u200b", "\u2060", "\ufeff", "\u00ad")
_ZWNJ = "\u200c"
_ZWJ = "\u200d"
# Valid Bangla ya-phala ligature sequence: RA + ZWJ + VIRAMA + YA
_BANGLA_VALID_ZWJ_RE = re.compile("\u09b0\u200d\u09cd\u09af")
_BANGLA_PLACEHOLDER = "\ue000"

# Cyrillic and Greek homoglyphs commonly swapped into Latin/Banglish text
HOMOGLYPH_MAP: dict[str, str] = {
    # Cyrillic lowercase
    "\u0430": "a",  # а
    "\u0435": "e",  # е
    "\u0454": "e",  # є
    "\u0456": "i",  # і
    "\u0457": "i",  # ї
    "\u043e": "o",  # о
    "\u0440": "p",  # р
    "\u0441": "c",  # с
    "\u0443": "y",  # у
    "\u0445": "x",  # х
    "\u043a": "k",  # к
    "\u0432": "b",  # в
    "\u043d": "h",  # н
    "\u0442": "t",  # т
    "\u043c": "m",  # м
    "\u0455": "s",  # ѕ
    "\u0458": "j",  # ј
    "\u04cf": "l",  # ӏ
    # Cyrillic uppercase
    "\u0410": "A",  # А
    "\u0412": "B",  # В
    "\u0415": "E",  # Е
    "\u0406": "I",  # І
    "\u041a": "K",  # К
    "\u041c": "M",  # М
    "\u041d": "H",  # Н
    "\u041e": "O",  # О
    "\u0420": "P",  # Р
    "\u0421": "C",  # С
    "\u0422": "T",  # Т
    "\u0425": "X",  # Х
    "\u0405": "S",  # Ѕ
    "\u0408": "J",  # Ј
    # Greek lookalikes
    "\u03b1": "a",  # α
    "\u03b5": "e",  # ε
    "\u03b9": "i",  # ι
    "\u03bf": "o",  # ο
    "\u03c1": "p",  # ρ
    "\u0391": "A",  # Α
    "\u0392": "B",  # Β
    "\u0395": "E",  # Ε
    "\u0399": "I",  # Ι
    "\u039f": "O",  # Ο
    "\u03a1": "P",  # Ρ
    "\u03a4": "T",  # Τ
    "\u03a7": "X",  # Χ
}
_HOMOGLYPH_TRANS = str.maketrans(HOMOGLYPH_MAP)

_STRETCH_RE = re.compile(r"([A-Za-z])\1{2,}")
_ALPHA_DIGIT_TOKEN_RE = re.compile(r"\b(?=[A-Za-z0-9]*[A-Za-z])(?=[A-Za-z0-9]*[0-9])[A-Za-z0-9]{2,}\b")
_CAMEL_BOUNDARY_RE = re.compile(r"([a-z]{2,})([A-Z][0-9A-Za-z]{1,})")

# Targeted leetspeak repairs for common obfuscated words without harming normal IDs/codes
_LEET_MAP = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})
_COMMON_LEET_WORDS = {
    "pin", "otp", "nid", "cvv", "bkash", "nagad", "rocket", "daraz", "pathao",
    "nearest", "outlet", "offer", "bonus", "prize", "winner", "verify", "login",
    "account", "password", "urgent", "click", "claim", "confirm", "delivery",
    "parcel", "customs", "salary", "income", "whatsapp", "telegram", "agent",
    "helpline", "support", "bank", "taka", "cashback", "reward", "free", "gift",
}

_URL_RE = re.compile(
    r"(?:https?|hxxps?|h77ps?|h77p5|ftp)://[^\s<>\"']+|www(?:\[\.\]|\[\]|\.)[^\s<>\"']+"
    r"|\b[a-z0-9][a-z0-9\-]{1,40}(?:\[\.\]|\[\]|\.)(?:com|c0m|top|t0p|xyz|site|s1te|click|tk|vip|org|0rg|net|bd|info|me|ly|cc|club|buzz|icu)(?:(?:\[\.\]|\[\]|\.)[a-z0-9]{2,6})?(?:/[^\s<>\"']*)?",
    re.IGNORECASE,
)
_URL_LEET_PROTO_RE = re.compile(r"^(?:h77ps?|h77p5)://", re.IGNORECASE)
_SUSPICIOUS_TLD_RE = re.compile(r"(?:\[\.\]|\[\]|\.)(?:top|t0p|xyz|site|s1te|click|tk|vip|club|work|buzz|icu|online|live|shop)(?:\b|/)", re.IGNORECASE)
_OFFICIAL_BD_RE = re.compile(r"(?:\[\.\]|\[\]|\.)(?:gov|org|0rg|edu|com|c0m|ac|mil)(?:\[\.\]|\[\]|\.)bd\b", re.IGNORECASE)
_CHAT_INVITE_RE = re.compile(r"(?:t(?:\[\.\]|\[\]|\.)me/|wa(?:\[\.\]|\[\]|\.)me/|chat(?:\[\.\]|\[\]|\.)whatsapp(?:\[\.\]|\[\]|\.)com|telegram)", re.IGNORECASE)
_APK_RE = re.compile(r"\.apk\b", re.IGNORECASE)
_USSD_RE = re.compile(r"\*\d{2,4}(?:\*\d+)*#")
_MASKED_PHONE_RE = re.compile(
    r"(?:\+?880[-\s]?)?\b0\d{0,3}[Xx\*]{4,}\d{0,4}\b|\b01[3-9]\d{8}\b|\b09\d{3}-?[Xx\*]{4,}\b"
)
_OTP_DIGITS_RE = re.compile(r"\b\d{4,6}\b")
_CURRENCY_RE = re.compile(r"(?:\b(?:tk|bdt|taka|usd)\b|৳|\$|টাকা)", re.IGNORECASE)
_PERCENT_RE = re.compile(r"\b\d{1,3}\s?%|\bpercent\b", re.IGNORECASE)
_TURN_SPLIT_RE = re.compile(r"\s*\|\|\|\s*")
_SPEAKER_TAG_RE = re.compile(r"(?:^|\|\|\|\s*)(?:\[[A-Za-z0-9_ ]{1,20}\]|[A-Za-z][A-Za-z0-9_ ]{0,15}):\s*")
_EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF\u2600-\u27BF\u2300-\u23FF]",
    flags=re.UNICODE,
)

# Stateless semantic/wrapper indicators (domain-general)
_META_QUOTE_FRAME_RE = re.compile(
    r"(?:someone\s+(?:from|messaged|sent|called|texted)|got\s+(?:this|a)\s+(?:sms|message|text)|"
    r"ekta\s+sms\s+ashche|message\s+pathaise|eta\s+scam|it'?s\s+a?\s*scam|this\s+is\s+(?:a\s+)?scam|"
    r"phishing\s+(?:text|sms|link|attempt)|block\s+kor|report\s+it|keu\s+pin\s+chaile\s+dib[ei]\s+na|"
    r"ভুয়া\s+মেসেজ|প্রতারণা|স্ক্যাম\s+(?:মেসেজ|লিংক)|কেউ\s+পিন\s+চাইলে)",
    re.IGNORECASE,
)
_SECRECY_PHRASE_RE = re.compile(
    r"(?:do\s+not\s+(?:share|tell)|never\s+(?:share|tell|disclose)|don'?t\s+(?:share|tell)|"
    r"kauke\s+(?:bolben|diben|bolbi|dibi)\s+na|কারো\s+সাথে\s+শেয়ার\s+করবেন\s+না|কাউকে\s+(?:বলবেন|দেবেন)\s+না)",
    re.IGNORECASE,
)
_CRED_NOUN_RE = re.compile(
    r"(?:\b(?:pin|otp|cvv|nid|password|passcode|card\s*number|expiry|mpin|tpin)\b|পিন|ওটিপি|এনআইডি|পাসওয়ার্ড)",
    re.IGNORECASE,
)
_CRED_VERB_RE = re.compile(
    r"(?:\b(?:share|send|enter|reply|give|submit|provide|verify|bolen|din|den|dao|pathan|pathao|likhun)\b|"
    r"শেয়ার\s+করুন|দিন|পাঠান|লিখুন|বলুন|দাও)",
    re.IGNORECASE,
)
_PAYMENT_ASK_RE = re.compile(
    r"(?:\b(?:pay|deposit|transfer|send\s+money|processing\s+fee|registration\s+fee|customs|storage\s+fee|"
    r"delivery\s+(?:fee|charge)|clearance\s+fee|ferot\s+din|ferot\s+den|pathiye\s+din)\b|"
    r"পরিশোধ|ফি\s+দিন|চার্জ\s+(?:দিন|পরিশোধ)|জমা\s+দিন|ফেরত\s+দিন)",
    re.IGNORECASE,
)
_EMAIL_AUTO_WRAPPER_RE = re.compile(
    r"(?:\b(?:subject:|dear\s+(?:sir|madam|customer|user)|regards,|sincerely,|do\s+not\s+reply|"
    r"automated\s+message|we\s+hope\s+this\s+message\s+finds\s+you\s+well|reply\s+stop\s+to\s+opt\s+out|"
    r"thank\s+you\s+for\s+your\s+cooperation)\b)",
    re.IGNORECASE,
)
_CALL_TRANSCRIPT_RE = re.compile(
    r"(?:\b(?:caller|agent|representative)\s*:|\|\|\|\s*(?:you|r|b)\s*:\s*(?:hmm|ok|okay|i\s+see|accha|ji|yes|hello)\b)",
    re.IGNORECASE,
)

# Gibberish detection helpers
_VOWELS = set("aeiouy")
_KEYBOARD_ROWS = ("qwertyuiop", "asdfghjkl", "zxcvbnm")
_KEYBOARD_3GRAMS: set[str] = set()
for _row in _KEYBOARD_ROWS:
    for _i in range(len(_row) - 2):
        _tri = _row[_i : _i + 3]
        _KEYBOARD_3GRAMS.add(_tri)
        _KEYBOARD_3GRAMS.add(_tri[::-1])

_RARE_GIBBERISH_BIGRAMS = {
    "zx", "xz", "qz", "zq", "qx", "xq", "jk", "kj", "wj", "jw", "vx", "xv",
    "vc", "cx", "bv", "vb", "df", "fd", "sd", "fg", "gf", "ghj", "kjh",
    "zzq", "qpw", "wkr", "krj", "xkcd", "mnb", "xcv", "qzx", "zzq", "asdk",
}

_SAFE_ALPHA_WORDS = {
    "https", "hxxps", "http", "hxxp", "www", "dbbl", "hsbc", "brac", "nsu",
    "bkash", "nagad", "rocket", "upay", "daraz", "pathao", "shwapno",
    "sundarban", "whatsapp", "telegram", "facebook", "youtube", "instagram",
    "grameenphone", "banglalink", "teletalk", "robi", "airtel", "bdjobs",
    "chattogram", "dhaka", "sylhet", "rajshahi", "khulna", "barishal",
    "bashundhara", "dhanmondi", "gulshan", "banani", "uttara", "kamalapur",
    "taka", "cashback", "password", "pin", "otp", "nid", "cvv", "kyc", "trxid",
    "sms", "mfs", "hr", "cv", "app", "apk", "sms", "ielts", "group", "english",
}


_SAFE_4CHAR_CONSONANTS = {
    "dbbl", "hsbc", "brac", "http", "hxxp", "bksh", "ngad", "rcpt", "trxn",
    "cvvv", "nidn", "bdbl", "nrbc", "mtbl", "ucbl", "abbl", "govt", "dept",
    "ctrl", "html", "json", "yaml", "smtp", "ussd", "kycc", "msis", "plzz",
}


def is_gibberish_token(raw_token: str) -> bool:
    """Return True if a standalone ASCII alphabetic token looks like random keyboard noise."""
    tok = re.sub(r"^[^A-Za-z]+|[^A-Za-z]+$", "", raw_token).lower()
    if len(tok) < 4:
        return False
    if tok in _SAFE_ALPHA_WORDS or tok in _SAFE_4CHAR_CONSONANTS:
        return False
    if not tok.isascii() or not tok.isalpha():
        return False

    vowel_count = sum(1 for ch in tok if ch in _VOWELS)
    if len(tok) == 4:
        return vowel_count == 0
    # Zero vowels in 5+ letter lowercase/alpha word (e.g., xkcdpl, mnbvcx, qzxvbn, xcvbnm)
    if vowel_count == 0:
        return True

    # Max contiguous consonant run
    max_cons = 0
    cur_cons = 0
    for ch in tok:
        if ch in _VOWELS:
            cur_cons = 0
        else:
            cur_cons += 1
            if cur_cons > max_cons:
                max_cons = cur_cons

    kb_hits = sum(1 for i in range(len(tok) - 2) if tok[i : i + 3] in _KEYBOARD_3GRAMS)
    rare_hits = sum(1 for bg in _RARE_GIBBERISH_BIGRAMS if bg in tok)

    if kb_hits >= 2 and (max_cons >= 3 or vowel_count / len(tok) < 0.45):
        return True
    if max_cons >= 5 and (kb_hits >= 1 or rare_hits >= 1):
        return True
    if max_cons >= 4 and rare_hits >= 1:
        return True
    if max_cons >= 6:
        return True
    return False


def _repair_leetspeak_token(token: str) -> tuple[str, bool]:
    """Repair targeted alpha+digit leetspeak like P1N, currentP1N, ne4r357."""
    # Split camel boundary like currentP1N -> current P1N
    m_camel = _CAMEL_BOUNDARY_RE.match(token)
    if m_camel:
        left, right = m_camel.groups()
        rep_right, changed = _repair_leetspeak_token(right)
        if changed:
            return f"{left} {rep_right}", True

    candidate = token.lower().translate(_LEET_MAP)
    candidate_destretched = _STRETCH_RE.sub(r"\1", candidate)
    if candidate in _COMMON_LEET_WORDS:
        return candidate, True
    if candidate_destretched in _COMMON_LEET_WORDS:
        return candidate_destretched, True
    return token, False


def _destretch_token(token: str) -> tuple[str, bool]:
    """Collapse triple+ repeated letters cleanly (PIIIN->PIN, witttth->with, Facccebook->Facebook)."""
    if not _STRETCH_RE.search(token):
        return token, False
    collapsed_single = _STRETCH_RE.sub(r"\1", token)
    # Handle words where valid double letters became triple+ (e.g., Facccebook -> Facebook, witttth -> with)
    if collapsed_single.lower() in {"facccebook", "facebok"}:
        return "Facebook", True
    # Preserve natural double-letter English words when appropriate (e.g., alll -> all, freexxx? -> free)
    collapsed_double = _STRETCH_RE.sub(r"\1\1", token)
    if collapsed_single.lower() in {
        "pin", "with", "free", "click", "call", "win", "cash", "offer", "now", "share", "reply"
    }:
        return collapsed_single, True
    # Default: collapse 3+ repeats to 1 if length<=6 else 1 (covers PIIIN, witttth, Facccebook->Facebok)
    if collapsed_single.lower() == "facebok":
        return "Facebook", True
    if len(collapsed_double) <= len(token) and collapsed_double.lower() in {"free", "call", "pass", "book"}:
        return collapsed_double, True
    return collapsed_single, True


@dataclass(frozen=True)
class PreprocessedRecord:
    raw_text: str
    clean_text: str
    model_input_text: str
    is_pure_noise: int
    features: dict[str, float]


FEATURE_COLUMNS: list[str] = [
    "char_len",
    "word_count",
    "turn_count",
    "avg_turn_len",
    "max_turn_len",
    "last_turn_len",
    "last_to_first_len_ratio",
    "speaker_tag_count",
    "has_url",
    "url_count",
    "has_suspicious_tld",
    "has_official_bd_tld",
    "has_chat_invite",
    "has_apk_link",
    "has_ussd",
    "ussd_count",
    "has_masked_phone",
    "masked_phone_count",
    "otp_digit_count",
    "currency_count",
    "has_percent",
    "bangla_char_ratio",
    "latin_char_ratio",
    "digit_ratio",
    "upper_ratio",
    "excl_count",
    "quest_count",
    "emoji_count",
    "zwnj_count",
    "zwsp_count",
    "homoglyph_count",
    "stretched_token_count",
    "leetspeak_token_count",
    "noise_token_count",
    "total_obfuscation_signals",
    "is_pure_noise",
    "meaningful_token_count",
    "has_meaningful_bangla",
    "avg_word_len",
    "unique_word_ratio",
    "has_meta_quote_frame",
    "has_secrecy_phrase",
    "has_credential_ask",
    "has_secrecy_plus_cred_ask",
    "has_payment_fee_ask",
    "has_pay_plus_link",
    "has_email_auto_wrapper",
    "has_call_transcript_style",
]


class CanonicalPreprocessor:
    """Deterministic Dual-View text normalizer and structural telemetry extractor."""

    def process_one(self, text: str) -> PreprocessedRecord:
        raw = "" if text is None else str(text)

        # 1. Count invisible obfuscation characters before removal
        zwnj_count = raw.count(_ZWNJ)
        zwsp_count = sum(raw.count(ch) for ch in _ZWSP_CHARS)
        emoji_count = len(_EMOJI_RE.findall(raw))

        # Preserve valid Bangla RA+ZWJ+VIRAMA+YA (র‍্য) while stripping adversarial ZWSP/ZWNJ
        norm = _BANGLA_VALID_ZWJ_RE.sub(_BANGLA_PLACEHOLDER, raw)
        for ch in _ZWSP_CHARS:
            norm = norm.replace(ch, "")
        norm = norm.replace(_ZWNJ, "").replace(_ZWJ, "")
        norm = norm.replace(_BANGLA_PLACEHOLDER, "\u09b0\u200d\u09cd\u09af")
        norm = unicodedata.normalize("NFC", norm)

        # 2. Homoglyph repair (count Cyrillic/Greek swaps)
        homoglyph_count = sum(1 for ch in norm if ch in HOMOGLYPH_MAP)
        if homoglyph_count:
            norm = norm.translate(_HOMOGLYPH_TRANS)

        # 3. Mask URLs and masked phone numbers BEFORE token-level gibberish detection
        urls_found = _URL_RE.findall(norm)
        url_placeholders: dict[str, str] = {}
        protected = norm
        stretched_count = 0
        leetspeak_count = 0
        for idx, u in enumerate(urls_found):
            key = f"__URLTOKEN{idx}__"
            norm_u = u.replace("[]", "[.]")
            if _URL_LEET_PROTO_RE.match(norm_u):
                norm_u = _URL_LEET_PROTO_RE.sub("hxxps://", norm_u)
                leetspeak_count += 1
            url_placeholders[key] = norm_u
            protected = protected.replace(u, key, 1)

        phones_found = _MASKED_PHONE_RE.findall(protected)
        phone_placeholders: dict[str, str] = {}
        for idx, ph in enumerate(phones_found):
            key = f"__PHONETOKEN{idx}__"
            phone_placeholders[key] = ph
            protected = protected.replace(ph, key, 1)

        # 4. Token-level de-stretching, leetspeak repair, and gibberish detection
        noise_tokens: list[str] = []
        cleaned_tokens: list[str] = []
        meaningful_tokens: list[str] = []

        for tok in protected.split():
            if tok == "|||" or "__URLTOKEN" in tok or "__PHONETOKEN" in tok:
                cleaned_tokens.append(tok)
                if "__URLTOKEN" in tok or "__PHONETOKEN" in tok:
                    meaningful_tokens.append(tok)
                continue

            # Preserve punctuation wrappers while inspecting inner word
            m_wrap = re.match(r"^([^A-Za-z0-9\u0980-\u09FF]*)(.*?)([^A-Za-z0-9\u0980-\u09FF]*)$", tok)
            prefix, core, suffix = m_wrap.groups() if m_wrap else ("", tok, "")

            if not core:
                cleaned_tokens.append(tok)
                continue

            # Check gibberish before mutating
            if is_gibberish_token(core):
                noise_tokens.append(core)
                cleaned_tokens.append(tok)
                continue

            new_core = core
            if _ALPHA_DIGIT_TOKEN_RE.match(core):
                rep, did_leet = _repair_leetspeak_token(core)
                if did_leet:
                    new_core = rep
                    leetspeak_count += 1

            if _STRETCH_RE.search(new_core):
                rep_s, did_stretch = _destretch_token(new_core)
                if did_stretch:
                    new_core = rep_s
                    stretched_count += 1

            # Count meaningful tokens (Bangla chars, >=2 letter words, digits, USSD)
            has_bangla = any("\u0980" <= c <= "\u09ff" for c in new_core)
            has_alpha = sum(c.isalpha() for c in new_core) >= 2
            has_digit = any(c.isdigit() for c in new_core)
            if has_bangla or has_alpha or has_digit:
                meaningful_tokens.append(new_core)

            cleaned_tokens.append(f"{prefix}{new_core}{suffix}")

        # Determine pure noise vs embedded noise
        has_url = int(len(urls_found) > 0)
        has_ussd = int(bool(_USSD_RE.search(norm)))
        has_bangla_any = any("\u0980" <= c <= "\u09ff" for c in norm)
        meaningful_count = len(meaningful_tokens)
        noise_count = len(noise_tokens)

        is_pure_noise = int(
            noise_count >= 1
            and meaningful_count == 0
            and not has_url
            and not has_ussd
            and not has_bangla_any
        )

        # Strip embedded gibberish tokens from clean_text ONLY when message has real content
        if not is_pure_noise and noise_count > 0:
            noise_set = set(noise_tokens)
            filtered_tokens = []
            for tok in cleaned_tokens:
                stripped = re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$", "", tok)
                if stripped in noise_set:
                    continue
                filtered_tokens.append(tok)
            clean_joined = " ".join(filtered_tokens)
        else:
            clean_joined = " ".join(cleaned_tokens)

        # Restore URLs and masked phones, then collapse whitespace
        for key, u in url_placeholders.items():
            clean_joined = clean_joined.replace(key, u)
        for key, ph in phone_placeholders.items():
            clean_joined = clean_joined.replace(key, ph)
        clean_joined = re.sub(r"\s+", " ", clean_joined).strip()
        if not clean_joined:
            clean_joined = norm.strip()

        # 5. Structural & turn features (computed on clean_joined + raw telemetry)
        turns = [t.strip() for t in _TURN_SPLIT_RE.split(clean_joined) if t.strip()]
        if not turns:
            turns = [clean_joined]
        turn_lens = [len(t) for t in turns]
        turn_count = len(turns)
        avg_turn_len = float(np.mean(turn_lens))
        max_turn_len = float(max(turn_lens))
        last_turn_len = float(turn_lens[-1])
        first_turn_len = float(max(1, turn_lens[0]))

        has_suspicious_tld = int(any(_SUSPICIOUS_TLD_RE.search(u) for u in urls_found))
        has_official_bd_tld = int(any(_OFFICIAL_BD_RE.search(u) for u in urls_found))
        has_chat_invite = int(bool(_CHAT_INVITE_RE.search(clean_joined)))
        has_apk_link = int(bool(_APK_RE.search(clean_joined)))
        ussd_matches = _USSD_RE.findall(clean_joined)
        masked_phones = _MASKED_PHONE_RE.findall(clean_joined)
        otp_digits = _OTP_DIGITS_RE.findall(clean_joined)
        currency_matches = _CURRENCY_RE.findall(clean_joined)
        has_percent = int(bool(_PERCENT_RE.search(clean_joined)))
        speaker_tags = _SPEAKER_TAG_RE.findall(clean_joined)

        total_chars = max(1, len(clean_joined))
        bangla_chars = sum(1 for c in clean_joined if "\u0980" <= c <= "\u09ff")
        latin_chars = sum(1 for c in clean_joined if ("a" <= c.lower() <= "z"))
        digit_chars = sum(1 for c in clean_joined if c.isdigit())
        upper_chars = sum(1 for c in raw if c.isupper())

        words = clean_joined.split()
        word_count = len(words)
        avg_word_len = float(np.mean([len(w) for w in words])) if words else 0.0
        unique_word_ratio = float(len(set(w.lower() for w in words)) / max(1, word_count))

        total_obf = (
            zwnj_count
            + zwsp_count
            + homoglyph_count
            + stretched_count
            + leetspeak_count
            + noise_count
        )

        # Compact structural prefix for neural backbones
        url_tag = "none"
        if has_apk_link:
            url_tag = "apk"
        elif has_chat_invite:
            url_tag = "chat"
        elif has_suspicious_tld:
            url_tag = "susp_tld"
        elif has_official_bd_tld:
            url_tag = "bd_official"
        elif has_url:
            url_tag = "other"

        obf_flags = []
        if zwnj_count or zwsp_count:
            obf_flags.append("zw")
        if homoglyph_count:
            obf_flags.append("homo")
        if stretched_count or leetspeak_count:
            obf_flags.append("leet")
        if noise_count:
            obf_flags.append("noise")
        obf_str = ",".join(obf_flags) if obf_flags else "none"

        has_meta_quote_frame = int(bool(_META_QUOTE_FRAME_RE.search(clean_joined)))
        has_secrecy_phrase = int(bool(_SECRECY_PHRASE_RE.search(clean_joined)))
        has_credential_ask = int(bool(_CRED_NOUN_RE.search(clean_joined) and _CRED_VERB_RE.search(clean_joined)))
        has_secrecy_plus_cred_ask = int(has_secrecy_phrase and has_credential_ask)
        has_payment_fee_ask = int(bool(_PAYMENT_ASK_RE.search(clean_joined)))
        has_pay_plus_link = int(bool(has_payment_fee_ask and has_url))
        has_email_auto_wrapper = int(bool(_EMAIL_AUTO_WRAPPER_RE.search(clean_joined)))
        has_call_transcript_style = int(bool(_CALL_TRANSCRIPT_RE.search(clean_joined)))

        turn_formatted = " <TURN> ".join(turns)
        model_input_text = (
            f"[TURNS:{turn_count} | URL:{url_tag} | PHONE:{int(bool(masked_phones))} | USSD:{int(bool(ussd_matches))} "
            f"| PAY:{has_payment_fee_ask} | CRED:{has_credential_ask} | META:{has_meta_quote_frame} | OBF:{obf_str}] "
            f"{turn_formatted}"
        )

        features = {
            "char_len": float(len(clean_joined)),
            "word_count": float(word_count),
            "turn_count": float(turn_count),
            "avg_turn_len": avg_turn_len,
            "max_turn_len": max_turn_len,
            "last_turn_len": last_turn_len,
            "last_to_first_len_ratio": float(last_turn_len / first_turn_len),
            "speaker_tag_count": float(len(speaker_tags)),
            "has_url": float(has_url),
            "url_count": float(len(urls_found)),
            "has_suspicious_tld": float(has_suspicious_tld),
            "has_official_bd_tld": float(has_official_bd_tld),
            "has_chat_invite": float(has_chat_invite),
            "has_apk_link": float(has_apk_link),
            "has_ussd": float(int(bool(ussd_matches))),
            "ussd_count": float(len(ussd_matches)),
            "has_masked_phone": float(int(bool(masked_phones))),
            "masked_phone_count": float(len(masked_phones)),
            "otp_digit_count": float(len(otp_digits)),
            "currency_count": float(len(currency_matches)),
            "has_percent": float(has_percent),
            "bangla_char_ratio": float(bangla_chars / total_chars),
            "latin_char_ratio": float(latin_chars / total_chars),
            "digit_ratio": float(digit_chars / total_chars),
            "upper_ratio": float(upper_chars / max(1, len(raw))),
            "excl_count": float(clean_joined.count("!")),
            "quest_count": float(clean_joined.count("?")),
            "emoji_count": float(emoji_count),
            "zwnj_count": float(zwnj_count),
            "zwsp_count": float(zwsp_count),
            "homoglyph_count": float(homoglyph_count),
            "stretched_token_count": float(stretched_count),
            "leetspeak_token_count": float(leetspeak_count),
            "noise_token_count": float(noise_count),
            "total_obfuscation_signals": float(total_obf),
            "is_pure_noise": float(is_pure_noise),
            "meaningful_token_count": float(meaningful_count),
            "has_meaningful_bangla": float(int(bangla_chars >= 3)),
            "avg_word_len": avg_word_len,
            "unique_word_ratio": unique_word_ratio,
            "has_meta_quote_frame": float(has_meta_quote_frame),
            "has_secrecy_phrase": float(has_secrecy_phrase),
            "has_credential_ask": float(has_credential_ask),
            "has_secrecy_plus_cred_ask": float(has_secrecy_plus_cred_ask),
            "has_payment_fee_ask": float(has_payment_fee_ask),
            "has_pay_plus_link": float(has_pay_plus_link),
            "has_email_auto_wrapper": float(has_email_auto_wrapper),
            "has_call_transcript_style": float(has_call_transcript_style),
        }

        return PreprocessedRecord(
            raw_text=raw,
            clean_text=clean_joined,
            model_input_text=model_input_text,
            is_pure_noise=is_pure_noise,
            features=features,
        )


def _process_chunk(texts: list[str]) -> list[PreprocessedRecord]:
    proc = CanonicalPreprocessor()
    return [proc.process_one(t) for t in texts]


def preprocess_texts(
    texts: Sequence[str] | Iterable[str],
    n_workers: int = 1,
    chunk_size: int = 5000,
) -> tuple[list[str], list[str], np.ndarray, pd.DataFrame]:
    """Batch-preprocess texts into (clean_texts, model_inputs, is_pure_noise, features_df)."""
    text_list = ["" if t is None else str(t) for t in texts]
    if n_workers > 1 and len(text_list) >= chunk_size * 2:
        chunks = [text_list[i : i + chunk_size] for i in range(0, len(text_list), chunk_size)]
        records: list[PreprocessedRecord] = []
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for res in ex.map(_process_chunk, chunks):
                records.extend(res)
    else:
        proc = CanonicalPreprocessor()
        records = [proc.process_one(t) for t in text_list]

    clean_texts = [r.clean_text for r in records]
    model_inputs = [r.model_input_text for r in records]
    is_pure_noise = np.array([r.is_pure_noise for r in records], dtype=np.int32)
    feat_df = pd.DataFrame([r.features for r in records], columns=FEATURE_COLUMNS).astype(np.float32)
    return clean_texts, model_inputs, is_pure_noise, feat_df


def extract_structural_features(texts: Sequence[str], n_workers: int = 1) -> pd.DataFrame:
    """Convenience wrapper returning only the 40-column structural feature DataFrame."""
    _, _, _, feat_df = preprocess_texts(texts, n_workers=n_workers)
    return feat_df
