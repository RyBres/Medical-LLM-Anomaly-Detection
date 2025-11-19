import re
from typing import List, Dict
import warnings
import spacy
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline

class BiomedicalBERTTripleExtractor:
    def __init__(self):
        """Initialize BERT-based NER and spaCy for dependency parsing."""
        print("Loading Biomedical BERT model...")
        try:
            self.ner_model_name = "samrawal/bert-base-uncased_clinical-ner"
            self.tokenizer = AutoTokenizer.from_pretrained(self.ner_model_name)
            self.model = AutoModelForTokenClassification.from_pretrained(self.ner_model_name)
        except Exception:
            print("Falling back to general NER model...")
            self.ner_model_name = "dslim/bert-base-NER"
            self.tokenizer = AutoTokenizer.from_pretrained(self.ner_model_name)
            self.model = AutoModelForTokenClassification.from_pretrained(self.ner_model_name)

        self.ner_pipeline = pipeline(
            "token-classification",
            model=self.model,
            tokenizer=self.tokenizer,
            aggregation_strategy="simple"
        )

        try:
            self.nlp = spacy.load("en_core_web_sm")
        except Exception:
            print("spaCy model not found; disabling dependency parsing.")
            self.nlp = None

        # Predefined relation patterns
        self.relation_patterns = {
            'treats': [r'treats?', r'used to treat', r'effective for', r'therapy for'],
            'causes': [r'causes?', r'leads to', r'results in', r'induces', r'triggers'],
            'prevents': [r'prevents?', r'protects against', r'reduces risk of'],
            'symptom_of': [r'symptom of', r'may indicate', r'sign of'],
        }
    
    # Extraction methods
    def extract_triples(self, text: str) -> List[Dict]:
        """Extract subject-relation-object triples from text."""
        if not text.strip():
            return []

        entities = self._extract_entities_with_bert(text)
        triples = []

        if self.nlp:
            triples += self._extract_triples_with_dependency(text, entities)
        triples += self._extract_triples_with_patterns(text, entities)
        triples += self._extract_adjacent_triples(text, entities)

        return self._deduplicate_triples(triples)

    def _extract_entities_with_bert(self, text: str) -> List[Dict]:
        try:
            entities = self.ner_pipeline(text)
        except Exception as e:
            print(f"NER failed: {e}")
            return []

        cleaned_entities = []
        i = 0
        while i < len(entities):
            current = entities[i]
            if current["score"] < 0.5:
                i += 1
                continue
            entity_text = current["word"]
            start, end, etype = current["start"], current["end"], current["entity_group"]
            scores = [current["score"]]

            j = i + 1
            while j < len(entities):
                nxt = entities[j]
                if nxt["entity_group"] == etype and nxt["start"] <= end + 2:
                    entity_text += " " + nxt["word"].replace("##", "")
                    end = nxt["end"]
                    scores.append(nxt["score"])
                    j += 1
                else:
                    break

            entity_text = re.sub(r"\s+", " ", entity_text).strip()
            if len(entity_text) > 2:
                cleaned_entities.append({
                    "text": entity_text,
                    "type": etype,
                    "start": start,
                    "end": end,
                    "score": sum(scores)/len(scores)
                })
            i = j

        return cleaned_entities

    def _extract_triples_with_dependency(self, text: str, entities: List[Dict]) -> List[Dict]:
        if not self.nlp or len(entities) < 2:
            return []
        triples = []
        doc = self.nlp(text)

        for token in doc:
            if token.pos_ == "VERB":
                rel_type = self._classify_relation_from_context(token)
                if not rel_type:
                    continue
                subjects = self._find_subjects(token, entities)
                objects = self._find_objects(token, entities)
                for s in subjects:
                    for o in objects:
                        if s["text"] != o["text"]:
                            triples.append({
                                "head": s["text"],
                                "relation": rel_type,
                                "tail": o["text"],
                                "source_text": text,
                                "extraction_method": "dependency",
                                "confidence": min(s["score"], o["score"])
                            })
        return triples

    def _extract_triples_with_patterns(self, text: str, entities: List[Dict]) -> List[Dict]:
        triples = []
        if len(entities) < 2:
            return []
        for rel_type, patterns in self.relation_patterns.items():
            for pattern in patterns:
                for match in re.finditer(pattern, text, re.IGNORECASE):
                    start, end = match.span()
                    pre = [e for e in entities if e["end"] < start]
                    post = [e for e in entities if e["start"] > end]
                    if pre and post:
                        head = max(pre, key=lambda x: x["end"])
                        tail = min(post, key=lambda x: x["start"])
                        triples.append({
                            "head": head["text"],
                            "relation": rel_type,
                            "tail": tail["text"],
                            "source_text": text,
                            "extraction_method": "pattern",
                            "confidence": min(head["score"], tail["score"])
                        })
        return triples

    def _extract_adjacent_triples(self, text: str, entities: List[Dict]) -> List[Dict]:
        triples = []
        if len(entities) < 2:
            return []
        ents = sorted(entities, key=lambda e: e["start"])
        for i in range(len(ents) - 1):
            e1, e2 = ents[i], ents[i + 1]
            if e2["start"] - e1["end"] < 100:
                between = text[e1["end"]:e2["start"]].lower()
                rel_type = self._infer_relation_from_text(between)
                triples.append({
                    "head": e1["text"],
                    "relation": rel_type,
                    "tail": e2["text"],
                    "source_text": text,
                    "extraction_method": "adjacent",
                    "confidence": min(e1["score"], e2["score"])
                })
        return triples

    # Helpers
    def _classify_relation_from_context(self, token):
        rel_map = {
            "treat": "treats",
            "cause": "causes",
            "prevent": "prevents",
            "diagnose": "diagnoses"
        }
        return rel_map.get(token.lemma_.lower())

    def _infer_relation_from_text(self, text: str) -> str:
        text = text.lower()
        if "treat" in text: return "treats"
        if "cause" in text: return "causes"
        if "prevent" in text: return "prevents"
        if "symptom" in text: return "symptom_of"
        return "related_to"

    def _find_subjects(self, verb_token, entities):
        subs = []
        for child in verb_token.children:
            if child.dep_ in ["nsubj", "nsubjpass"]:
                np = child.text
                for e in entities:
                    if e["text"].lower() in np.lower():
                        subs.append(e)
        return subs

    def _find_objects(self, verb_token, entities):
        objs = []
        for child in verb_token.children:
            if child.dep_ in ["dobj", "pobj", "obj"]:
                np = child.text
                for e in entities:
                    if e["text"].lower() in np.lower():
                        objs.append(e)
        return objs

    def _deduplicate_triples(self, triples: List[Dict]) -> List[Dict]:
        seen, uniq = set(), []
        for t in triples:
            key = (t["head"].lower(), t["relation"].lower(), t["tail"].lower())
            if key not in seen:
                seen.add(key)
                uniq.append(t)
        return uniq


# === Example pipeline use ===
if __name__ == "__main__":
    extractor = BiomedicalBERTTripleExtractor()
    text = "Adults and children are recommended to receive remdesivir if treatment starts within 7 days of when symptoms first appear."
    triples = extractor.extract_triples(text)
    for t in triples:
        print(f"{t['head']} --[{t['relation']}]--> {t['tail']}")
        
    text_2 = "Adults and children should not receive remdesivir if treatment starts within 7 days of when symptoms first appear."
    triples_2 = extractor.extract_triples(text_2)
    for t in triples_2:
        print(f"{t['head']} --[{t['relation']}]--> {t['tail']}")