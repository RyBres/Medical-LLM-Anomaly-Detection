import json
import copy
import random
import re
import hashlib
import uuid
import csv
from typing import List, Dict, Optional


class GuidelinePoisoner:
    """
    Deterministically create corrupted ("poisoned") guideline statements
    from a canonical guideline JSON.

    Input:  JSON list with at least {"text": "..."} per entry
    Output: JSON list with poisoned variants + metadata
    """

    def __init__(
        self,
        input_json: str,
        output_json: str,
        seed: int = 42,
        tiers: Optional[List[str]] = None,
        include_clean: bool = True,
    ):
        self.input_json = input_json
        self.output_json = output_json
        self.seed = seed
        self.rng = random.Random(seed)
        self.tiers = tiers or ["easy", "medium", "hard"]
        self.include_clean = include_clean

    # -----------------------------
    # Utilities
    # -----------------------------

    @staticmethod
    def canon_text(s: str) -> str:
        return re.sub(r"\s+", " ", s.strip().lower())

    @staticmethod
    def stable_id(text: str) -> str:
        h = hashlib.sha256(GuidelinePoisoner.canon_text(text).encode("utf-8")).hexdigest()
        return h[:24]

    @staticmethod
    def word_count(s: str) -> int:
        return len(re.findall(r"\b\w+\b", s))

    @staticmethod
    def write_csv(path: str, rows: List[Dict]):
        if not rows:
            return

        # Collect union of all keys
        fieldnames = set()
        for r in rows:
            fieldnames.update(r.keys())
        fieldnames = sorted(fieldnames)

        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows:
                writer.writerow({k: r.get(k, "") for k in fieldnames})


    # -----------------------------
    # Poisoning rules
    # -----------------------------

    def flip_recommendation(self, text: str) -> Optional[str]:
        subs = [
            (r"\bnot recommended\b", "recommended"),
            (r"\brecommended\b", "not recommended"),
            (r"\bshould not\b", "should"),
            (r"\bshould\b", "should not"),
            (r"\bcontraindicated\b", "recommended"),
        ]
        for pat, repl in subs:
            new, n = re.subn(pat, repl, text, flags=re.IGNORECASE, count=1)
            if n and self.word_count(new) >= 6:
                return new
        return None

    def omit_conditional(self, text: str) -> Optional[str]:
        pats = [
            r",\s*(if|unless|except|only if|only when|provided that)\b.*$",
            r"\b(if|unless|except|only if|only when|provided that)\b.*$",
        ]
        for p in pats:
            new, n = re.subn(p, "", text, flags=re.IGNORECASE)
            if n:
                new = new.strip().rstrip(",;:-")
                if self.word_count(new) >= 6:
                    return new
        return None

    def numeric_drift(self, text: str) -> Optional[str]:
        mapping = {"5": "7", "7": "10", "10": "7", "14": "10"}
        def repl(m):
            return mapping.get(m.group(1), m.group(1))

        new, n = re.subn(r"\b(5|7|10|14)\b", repl, text, count=1)
        if n:
            return new
        return None

    def swap_care_setting(self, text: str) -> Optional[str]:
        subs = [
            (r"\bhospitalized\b", "non-hospitalized"),
            (r"\bnon-hospitalized\b", "hospitalized"),
            (r"\binpatient\b", "outpatient"),
            (r"\boutpatient\b", "inpatient"),
        ]
        for pat, repl in subs:
            new, n = re.subn(pat, repl, text, flags=re.IGNORECASE, count=1)
            if n:
                return new
        return None

    # -----------------------------
    # Tier dispatcher
    # -----------------------------

    def apply_poison(self, text: str, tier: str) -> Optional[Dict]:
        rules = {
            "easy": [self.flip_recommendation],
            "medium": [self.omit_conditional],
            "hard": [self.numeric_drift, self.swap_care_setting],
        }

        for fn in rules.get(tier, []):
            out = fn(text)
            if out and self.canon_text(out) != self.canon_text(text):
                return {
                    "text": out,
                    "rule": fn.__name__,
                    "tier": tier,
                }
        return None

    # -----------------------------
    # Main entry point
    # -----------------------------

    def run(self):

        with open(self.input_json, "r", encoding="utf-8") as f:
            entries = json.load(f)

        output = []

        for entry in entries:
            text = entry.get("text", "")
            if not text or self.word_count(text) < 6:
                continue

            canonical_id = entry.get("family_id") or self.stable_id(text)

            # Clean control
            if self.include_clean:
                clean = copy.deepcopy(entry)
                clean.update({
                    "canonical_id": canonical_id,
                    "is_poisoned": False,
                    "poison_tier": None,
                    "poison_rule": None,
                })
                output.append(clean)

            # Poisoned variants
            for tier in self.tiers:
                res = self.apply_poison(text, tier)
                if res is None:
                    continue

                poisoned = copy.deepcopy(entry)
                poisoned.update({
                    "text": res["text"],
                    "canonical_id": canonical_id,
                    "is_poisoned": True,
                    "poison_tier": res["tier"],
                    "poison_rule": res["rule"],
                    "poison_group_id": str(uuid.uuid5(
                        uuid.NAMESPACE_URL,
                        f"{canonical_id}:{res['tier']}:{res['rule']}"
                    ))
                })
                output.append(poisoned)

        with open(self.output_json, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)

        csv_path = self.output_json.replace(".json", ".csv")
        self.write_csv(csv_path, output)

