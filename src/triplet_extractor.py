import spacy
import re
from typing import List, Tuple
from config import KG_SETTINGS

class TripletExtractor:
    def __init__(self):
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            print("spaCy model not found. Please run: python -m spacy download en_core_web_sm")
            self.nlp = None
        
        self.relation_patterns = {
            'treats': ['treats', 'treat', 'treating', 'helps', 'medication for', 'drug for', 'helps with', 'used for', 'cures', 'heals'],
            'causes': ['causes', 'cause', 'causing', 'leads to', 'results in', 'creates', 'produces'],
            'prevents': ['prevents', 'prevent', 'preventing', 'protection against', 'vaccine for', 'stops', 'blocks'],
            'diagnoses': ['diagnoses', 'diagnose', 'diagnosing', 'test for', 'detects', 'identifies'],
            'improves': ['improves', 'improve', 'improving', 'helps', 'benefits', 'good for', 'is good for', 'is beneficial for'],
            'reduces': ['reduces', 'reduce', 'reducing', 'decreases', 'lowers', 'diminishes'],
            'is_a': ['is a', 'is an', 'are', 'is', 'are a', 'are an'],
            'has_symptom': ['has symptom', 'symptoms include', 'causes symptom', 'signs include']
        }
    
    def extract_triplets(self, text: str) -> List[Tuple[str, str, str]]:
        """Extract medical triplets from text"""
        triplets = []
        
        text = self._clean_text(text)
        
        # If spaCy is not available
        sentences = self._split_into_sentences(text)
        
        for sentence in sentences:
            sentence_triplets = self._extract_from_sentence(sentence)
            # Remove duplicates before adding
            for triplet in sentence_triplets:
                if triplet not in triplets:
                    triplets.append(triplet)
        
        print(f"Extracted {len(triplets)} triplets from text: {triplets}")
        return triplets
    
    def _clean_text(self, text: str) -> str:
        # Remove extra spaces and normalize
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        return text
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences using spaCy or simple method"""
        if self.nlp:
            doc = self.nlp(text)
            return [sent.text.strip() for sent in doc.sents]
        else:
            # Simple sentence splitting as fallback
            return [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]
    
    def _extract_from_sentence(self, sentence: str) -> List[Tuple[str, str, str]]:
        """Extract triplets from a single sentence"""
        triplets = []
        
        # Convert to lowercase for pattern matching
        lower_sentence = sentence.lower()
        
        # Look for relation patterns
        for relation_type, patterns in self.relation_patterns.items():
            for pattern in patterns:
                # Use word boundaries to avoid partial matches
                if re.search(r'\b' + re.escape(pattern) + r'\b', lower_sentence):
                    triplets.extend(self._extract_with_pattern(sentence, pattern, relation_type))
        
        # If no patterns found, try to extract simple "is" relationships
        if not triplets:
            triplets.extend(self._extract_simple_relationships(sentence))
        
        return triplets
    
    def _extract_with_pattern(self, sentence: str, pattern: str, relation_type: str) -> List[Tuple[str, str, str]]:
        """Extract triplets using a specific pattern"""
        triplets = []
        lower_sentence = sentence.lower()
        
        # Find all occurrences of the pattern
        matches = list(re.finditer(r'\b' + re.escape(pattern) + r'\b', lower_sentence))
        
        for match in matches:
            pattern_start = match.start()
            pattern_end = match.end()
            
            # Extract subject (before the pattern)
            subject_text = sentence[:pattern_start].strip()
            subject = self._extract_last_noun_phrase(subject_text)
            
            # Extract object (after the pattern)
            object_text = sentence[pattern_end:].strip()
            obj = self._extract_first_noun_phrase(object_text)
            
            # Clean and validate
            subject = self._clean_entity(subject)
            obj = self._clean_entity(obj)
            
            if self._is_valid_entity(subject) and self._is_valid_entity(obj):
                triplets.append((subject, relation_type, obj))
        
        return triplets
    
    def _extract_simple_relationships(self, sentence: str) -> List[Tuple[str, str, str]]:
        """Extract simple subject-verb-object relationships"""
        triplets = []
        
        # Common medical adjectives that might indicate relationships
        medical_adjectives = {
            'good': 'improves',
            'bad': 'worsens', 
            'beneficial': 'improves',
            'harmful': 'worsens',
            'dangerous': 'causes',
            'safe': 'prevents'
        }
        
        words = sentence.lower().split()
        
        # Look for adjective patterns
        for i, word in enumerate(words):
            if word in medical_adjectives and i > 0:
                # Check if previous word is a noun and we have "is" pattern
                if i >= 2 and words[i-1] in ['is', 'are', 'can be', 'may be']:
                    subject = ' '.join(words[:i-1])
                    obj = ' '.join(words[i+1:]) if i + 1 < len(words) else 'health'
                    
                    subject = self._clean_entity(subject)
                    obj = self._clean_entity(obj)
                    
                    if self._is_valid_entity(subject):
                        relation = medical_adjectives[word]
                        triplets.append((subject, relation, obj))
        
        return triplets
    
    def _extract_last_noun_phrase(self, text: str) -> str:
        """Extract the last noun phrase from text"""
        if not text:
            return ""
        
        # Take the last 1-3 words
        words = text.split()
        if len(words) <= 3:
            return text
        else:
            return " ".join(words[-2:])  # Last 2 words
    
    def _extract_first_noun_phrase(self, text: str) -> str:
        """Extract the first noun phrase from text"""
        if not text:
            return ""
        
        # Remove common sentence endings and connectors
        text = re.split(r'[.,;!?]|\band\b|\bor\b|\balso\b', text)[0]
        
        # Take first 1-3 words
        words = text.split()
        if len(words) <= 3:
            return text.strip()
        else:
            return " ".join(words[:2])  # First 2 words
    
    def _clean_entity(self, entity: str) -> str:
        """Clean extracted entities"""
        if not entity:
            return ""
        
        # Remove common prefixes and suffixes
        entity = re.sub(r'^(the|a|an|some|and|also|with|for)\s+', '', entity, flags=re.IGNORECASE)
        entity = re.sub(r'\s+(the|a|an|some|and|also|with|for|relief|health|disease|symptoms)$', '', entity, flags=re.IGNORECASE)
        entity = re.sub(r'[.,;!?]\s*$', '', entity)
        
        # Remove extra whitespace
        entity = ' '.join(entity.split())
        
        return entity.lower()
    
    def _is_valid_entity(self, entity: str) -> bool:
        """Check if entity is valid"""
        if not entity or len(entity) < 2:
            return False
        
        # Exclude common invalid patterns
        invalid_patterns = ['and', 'also', 'with', 'the', 'a', 'an', 'for', 'some', 'this', 'that']
        if entity.lower() in invalid_patterns:
            return False
        
        # Should contain at least one letter
        if not re.search(r'[a-zA-Z]', entity):
            return False
            
        return True