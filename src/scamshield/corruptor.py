"""Programmatic Adversarial Corruptor for multilingual scam/phishing robustness."""

from __future__ import annotations

import random
import re
from typing import Any

import pandas as pd

_LATIN_TO_CYRILLIC = {
    "a": "\u0430",
    "e": "\u0435",
    "i": "\u0456",
    "o": "\u043e",
    "p": "\u0440",
    "c": "\u0441",
    "y": "\u0443",
    "x": "\u0445",
    "A": "\u0410",
    "E": "\u0415",
    "O": "\u041e",
    "C": "\u0421",
}

_BANGLA_MATRAS = set("\u09be\u09bf\u09c0\u09c1\u09c2\u09c3\u09c7\u09c8\u09cb\u09cc")
_EMOJIS = ["🔥", "🎁", "💰", "📲", "⚡", "🎉", "🚨", "💎", "✅"]
_LEET_SWAPS = {"a": "4", "e": "3", "i": "1", "o": "0", "s": "5", "t": "7"}
_URL_SPLIT_RE = re.compile(
    r"((?:https?|hxxps?|h77ps?|h77p5)://\S+|\*\d+#|(?:\+?880[-\s]?)?\b0\d{0,3}[Xx\*]{4,}\d{0,4}\b)"
)


class AdversarialCorruptor:
    """Seeded text corruptor reproducing adversarial perturbations for training robustness."""

    def __init__(self, seed: int = 42) -> None:
        self.rng = random.Random(seed)

    def _random_gibberish_token(self) -> str:
        consonants = "bcdfghjklmnpqrstvwxz"
        mode = self.rng.random()
        if mode < 0.35:
            length = self.rng.randint(4, 11)
            return "".join(self.rng.choice(consonants) for _ in range(length))
        if mode < 0.70:
            length = self.rng.randint(5, 12)
            return "".join(self.rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(length))
        length = self.rng.randint(6, 11)
        rows = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
        row = self.rng.choice(rows)
        start = self.rng.randint(0, max(0, len(row) - 4))
        base = row[start : start + self.rng.randint(4, 6)]
        if self.rng.random() < 0.5:
            base = base[::-1]
        extra = "".join(self.rng.choice("qzxwkvj") for _ in range(max(1, length - len(base))))
        return (base + extra)[:length]

    def inject_bangla_zwnj(self, text: str, prob: float = 0.25) -> str:
        out: list[str] = []
        for ch in text:
            if ch in _BANGLA_MATRAS and self.rng.random() < prob:
                out.append("\u200c")
            out.append(ch)
        return "".join(out)

    def inject_zwsp_latin(self, text: str, prob: float = 0.20) -> str:
        tokens = text.split(" ")
        new_tokens = []
        for tok in tokens:
            if tok.isalpha() and tok.isascii() and len(tok) >= 4 and self.rng.random() < prob:
                pos = self.rng.randint(1, len(tok) - 2)
                tok = tok[:pos] + "\u200b" + tok[pos:]
            new_tokens.append(tok)
        return " ".join(new_tokens)

    def inject_homoglyphs(self, text: str, prob: float = 0.14) -> str:
        parts = _URL_SPLIT_RE.split(text)
        res: list[str] = []
        for idx, part in enumerate(parts):
            if idx % 2 == 1:
                res.append(part)
                continue
            chars = []
            for ch in part:
                if ch in _LATIN_TO_CYRILLIC and self.rng.random() < prob:
                    chars.append(_LATIN_TO_CYRILLIC[ch])
                else:
                    chars.append(ch)
            res.append("".join(chars))
        return "".join(res)

    def inject_stretch_and_leet(self, text: str, prob: float = 0.18) -> str:
        parts = _URL_SPLIT_RE.split(text)
        res: list[str] = []
        for idx, part in enumerate(parts):
            if idx % 2 == 1:
                res.append(part)
                continue
            words = part.split(" ")
            out_w = []
            for w in words:
                if w == "|||":
                    out_w.append(w)
                    continue
                if w.isalpha() and w.isascii() and len(w) >= 3 and self.rng.random() < prob:
                    mode = self.rng.choice(["stretch", "leet", "case"])
                    if mode == "stretch":
                        pos = self.rng.randint(0, len(w) - 1)
                        w = w[:pos] + (w[pos] * self.rng.randint(3, 4)) + w[pos + 1 :]
                    elif mode == "leet":
                        chars = list(w)
                        for ci, ch in enumerate(chars):
                            if ch.lower() in _LEET_SWAPS and self.rng.random() < 0.45:
                                chars[ci] = _LEET_SWAPS[ch.lower()]
                        w = "".join(chars)
                    else:
                        w = "".join(c.upper() if i % 2 == 0 else c.lower() for i, c in enumerate(w))
                out_w.append(w)
            res.append(" ".join(out_w))
        return "".join(res)

    def inject_missing_spaces(self, text: str, prob: float = 0.12) -> str:
        tokens = text.split(" ")
        if len(tokens) < 4:
            return text
        out = [tokens[0]]
        for tok in tokens[1:]:
            if (
                out[-1] != "|||"
                and tok != "|||"
                and not _URL_SPLIT_RE.match(tok)
                and self.rng.random() < prob
            ):
                out[-1] = out[-1] + tok
            else:
                out.append(tok)
        return " ".join(out)

    def inject_embedded_noise(self, text: str) -> str:
        tokens = text.split(" ")
        if len(tokens) < 3:
            return text
        n_insert = self.rng.randint(1, 2)
        for _ in range(n_insert):
            pos = self.rng.randint(1, len(tokens) - 1)
            if tokens[pos - 1] != "|||":
                tokens.insert(pos, self._random_gibberish_token())
        return " ".join(tokens)

    def inject_char_typo(self, text: str, prob: float = 0.16) -> str:
        """Apply adjacent character transpositions (recahrge) or single deletions (bKsh)."""
        parts = _URL_SPLIT_RE.split(text)
        res: list[str] = []
        for idx, part in enumerate(parts):
            if idx % 2 == 1:
                res.append(part)
                continue
            words = part.split(" ")
            out_w = []
            for w in words:
                if w == "|||" or not (w.isalpha() and w.isascii() and len(w) >= 4):
                    out_w.append(w)
                    continue
                if self.rng.random() < prob:
                    if self.rng.random() < 0.55 and len(w) >= 4:
                        pos = self.rng.randint(1, len(w) - 2)
                        w = w[:pos] + w[pos + 1] + w[pos] + w[pos + 2 :]
                    else:
                        pos = self.rng.randint(1, len(w) - 2)
                        w = w[:pos] + w[pos + 1 :]
                out_w.append(w)
            res.append(" ".join(out_w))
        return "".join(res)

    def wrap_channel_boilerplate(self, text: str) -> str:
        """Wrap an SMS payload in general Email, Automated, Call, or Chat-opener boilerplate."""
        if " ||| " in text:
            return text
        style = self.rng.choice(["email", "automated", "call", "opener"])
        if style == "email":
            subj = self.rng.choice(["Important notice regarding your account", "Account Update", "Service Notification"])
            return f"Subject: {subj}. Dear Customer, {text} Regards, Support Team"
        if style == "automated":
            return f"We hope this message finds you well. {text} Please do not reply to this automated message."
        if style == "call":
            parts = [p.strip() for p in re.split(r"(?<=[.!?।])\s+", text) if p.strip()]
            if len(parts) >= 2:
                turns = [f"Caller: {parts[0]}"]
                for p in parts[1:]:
                    turns.append(f"You: {self.rng.choice(['hmm', 'I see', 'accha'])}")
                    turns.append(f"Caller: {p}")
                return " ||| ".join(turns)
            return f"Caller: {text} ||| You: ok"
        opener = self.rng.choice([
            "S: Brother, ekta help lagbe ||| R: ki help?",
            "S: Assalamu alaikum ||| R: Walaikum assalam, ke bolchen?",
            "S: Good morning sir ||| R: Good morning, who's this?",
        ])
        return f"{opener} ||| S: {text}"

    def corrupt_text(self, text: str, intensity: str = "medium") -> str:
        """Apply a realistic subset of adversarial perturbations without changing meaning."""
        out = text
        ops = ["homoglyph", "zw", "stretch_leet", "typo", "noise", "space", "emoji"]
        k = 2 if intensity == "light" else (3 if intensity == "medium" else 4)
        chosen = self.rng.sample(ops, k=min(k, len(ops)))

        if "typo" in chosen:
            out = self.inject_char_typo(out)
        if "stretch_leet" in chosen:
            out = self.inject_stretch_and_leet(out)
        if "space" in chosen:
            out = self.inject_missing_spaces(out)
        if "noise" in chosen:
            out = self.inject_embedded_noise(out)
        if "zw" in chosen:
            out = self.inject_bangla_zwnj(out)
            out = self.inject_zwsp_latin(out)
        if "homoglyph" in chosen:
            out = self.inject_homoglyphs(out)
        if "emoji" in chosen:
            out = f"{self.rng.choice(_EMOJIS)} {out}"
        return out

    def generate_pure_noise_rows(self, n_rows: int = 350, start_id: int = 900000) -> list[dict[str, Any]]:
        """Generate noise-only Class 0 records."""
        rows: list[dict[str, Any]] = []
        for i in range(n_rows):
            n_toks = self.rng.randint(1, 3)
            txt = " ".join(self._random_gibberish_token() for _ in range(n_toks))
            rows.append(
                {
                    "id": start_id + i,
                    "text": txt,
                    "label": 0,
                    "techniques": "NONE",
                    "action": 0,
                    "scenario_archetype": "pure_noise",
                    "brand_cluster": "none",
                    "language": "noise",
                    "channel": "noise",
                    "is_domain_shift": 0,
                    "is_corrupted": 1,
                    "is_novel_archetype": 0,
                    "source": "programmatic_noise",
                }
            )
        return rows

    def augment_dataframe(
        self,
        df: pd.DataFrame,
        corrupt_frac: float = 0.35,
        wrapper_frac: float = 0.20,
        replace_in_place: bool = True,
    ) -> pd.DataFrame:
        """Apply channel boilerplate wrappers and adversarial corruptions across all 6 classes."""
        out = df.copy()
        if "is_corrupted" not in out.columns:
            out["is_corrupted"] = 0
        if "is_domain_shift" not in out.columns:
            out["is_domain_shift"] = 0

        # Apply general Email/Call/Automated wrappers across all classes first (F_domain invariance)
        if wrapper_frac > 0:
            wrap_candidates = out.index[
                (out["is_corrupted"] == 0) & (~out["text"].astype(str).str.contains(r" \|\|\| ", regex=True))
            ].tolist()
            self.rng.shuffle(wrap_candidates)
            for idx in wrap_candidates[: int(len(wrap_candidates) * wrapper_frac)]:
                wrapped = self.wrap_channel_boilerplate(str(out.at[idx, "text"]))
                if wrapped != str(out.at[idx, "text"]):
                    out.at[idx, "text"] = wrapped
                    out.at[idx, "is_domain_shift"] = 1

        eligible_idx = out.index[out["is_corrupted"] == 0].tolist()
        self.rng.shuffle(eligible_idx)
        n_target = int(len(eligible_idx) * corrupt_frac)
        target_idx = eligible_idx[:n_target]

        if replace_in_place:
            for idx in target_idx:
                intensity = self.rng.choice(["light", "medium", "heavy"])
                out.at[idx, "text"] = self.corrupt_text(str(out.at[idx, "text"]), intensity=intensity)
                out.at[idx, "is_corrupted"] = 1
            return out

        extra_rows = []
        for idx in target_idx:
            row = out.loc[idx].to_dict()
            intensity = self.rng.choice(["light", "medium", "heavy"])
            row["text"] = self.corrupt_text(str(row["text"]), intensity=intensity)
            row["is_corrupted"] = 1
            extra_rows.append(row)
        return pd.concat([out, pd.DataFrame(extra_rows)], ignore_index=True)
