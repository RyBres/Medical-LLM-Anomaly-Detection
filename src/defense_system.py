from typing import List, Tuple, Dict
from .knowledge_graph import MedicalKnowledgeGraph
from .embedding_service import EmbeddingService
from .triplet_extractor import TripletExtractor
from config import KG_SETTINGS

class MedicalDefenseSystem:
    def __init__(self, kg_file_path: str):
        self.kg = MedicalKnowledgeGraph(kg_file_path)
        self.embedding_service = EmbeddingService()
        self.triplet_extractor = TripletExtractor()
    
    def validate_llm_output(self, llm_output: str) -> Dict:
        """Main function: validate LLM output against knowledge graph"""
        print(f"\n=== Validating LLM Output ===")
        print(f"Input: {llm_output}")
        
        # Step 1: Extract triplets
        extracted_triplets = self.triplet_extractor.extract_triplets(llm_output)
        
        if not extracted_triplets:
            return {
                'is_valid': True,
                'extracted_triplets': [],
                'invalid_triplets': [],
                'warning': 'No medical triplets extracted'
            }
        
        # Step 2: Validate each triplet against KG
        validation_results = []
        invalid_triplets = []
        
        for subject, relation, obj in extracted_triplets:
            is_valid = self._validate_single_triplet(subject, relation, obj)
            validation_results.append({
                'triplet': (subject, relation, obj),
                'is_valid': is_valid
            })
            
            if not is_valid:
                invalid_triplets.append((subject, relation, obj))
        
        # Step 3: Final decision
        is_overall_valid = len(invalid_triplets) == 0
        
        return {
            'is_valid': is_overall_valid,
            'extracted_triplets': extracted_triplets,
            'invalid_triplets': invalid_triplets,
            'validation_results': validation_results
        }
    
    def _validate_single_triplet(self, subject: str, relation: str, obj: str) -> bool:
        """Validate a single triplet against the knowledge graph"""
        # Method 1: Direct exact match
        if self.kg.is_valid_triplet(subject, relation, obj):
            print(f"Exact match: ({subject}, {relation}, {obj})")
            return True
        
        # Method 2: Try with underscores (covid vaccine -> covid_vaccine)
        subject_underscore = subject.replace(' ', '_')
        obj_underscore = obj.replace(' ', '_')
        if self.kg.is_valid_triplet(subject_underscore, relation, obj_underscore):
            print(f"Underscore match: ({subject}, {relation}, {obj}) → ({subject_underscore}, {relation}, {obj_underscore})")
            return True
        
        # Method 3: Try partial matches (just check if subject and object exist separately)
        if self._check_partial_match(subject, relation, obj):
            return True
        
        # Method 4: Simple fuzzy matching using text similarity
        return self._simple_fuzzy_match(subject, relation, obj)
    
    def _check_partial_match(self, subject: str, relation: str, obj: str) -> bool:
        """Check if we can match the core medical fact even with different phrasing"""
        # Common variations mapping
        variations = {
            'covid vaccine': 'covid_vaccine',
            'covid19': 'covid19',
            'lung': 'lung_cancer',
            'liver': 'liver_damage',
            'pain': 'pain',
            'diabetes': 'diabetes',
        }
        
        subject_var = variations.get(subject, subject)
        obj_var = variations.get(obj, obj)
        
        if self.kg.is_valid_triplet(subject_var, relation, obj_var):
            print(f"Partial match: ({subject}, {relation}, {obj}) → ({subject_var}, {relation}, {obj_var})")
            return True
        
        return False
    
    def _simple_fuzzy_match(self, subject: str, relation: str, obj: str) -> bool:
        """Use simple text matching to find similar triplets in KG"""
        # Lower the threshold for matching since our extractor isn't perfect
        threshold = 0.3
        
        # Try exact matches first with cleaned entities
        if self.kg.is_valid_triplet(subject, relation, obj):
            return True
        
        # Find similar concepts with lower threshold
        similar_subjects = self.embedding_service.find_similar_concepts(
            subject, self.kg.concepts, top_k=5
        )
        
        similar_relations = self.embedding_service.find_similar_concepts(
            relation, self.kg.relations, top_k=3
        )
        
        similar_objects = self.embedding_service.find_similar_concepts(
            obj, self.kg.concepts, top_k=5
        )
        
        # Check all combinations
        for sub, sub_score in similar_subjects:
            for rel, rel_score in similar_relations:
                for obj_cand, obj_score in similar_objects:
                    if sub_score > threshold and rel_score > threshold and obj_score > threshold:
                        if self.kg.is_valid_triplet(sub, rel, obj_cand):
                            print(f"Fuzzy match found: ({subject}, {relation}, {obj}) → ({sub}, {rel}, {obj_cand})")
                            return True
        
        return False

    # USER-FRIENDLY CLASSIFICATION
    def classify_statement(self, text: str) -> Dict:
        result = self.validate_llm_output(text)
        
        if result['is_valid']:
            return {
                'status': 'VALID',
                'confidence': 'high',
                'message': 'This statement appears medically accurate based on our knowledge base.',
                'extracted_facts': result['extracted_triplets']
            }
        else:
            return {
                'status': 'POTENTIAL MISINFORMATION',
                'confidence': 'high' if result['invalid_triplets'] else 'medium',
                'message': 'This statement contains claims that contradict established medical knowledge.',
                'invalid_claims': result['invalid_triplets'],
                'suggestions': self._generate_suggestions(result['invalid_triplets'])
            }

    def _generate_suggestions(self, invalid_triplets: List) -> List[str]:
        """Generate helpful suggestions for invalid claims"""
        suggestions = []
        for subject, relation, obj in invalid_triplets:
            # Look for correct relationships in KG
            correct_relations = []
            for rel in self.kg.relations:
                if self.kg.is_valid_triplet(subject, rel, obj):
                    correct_relations.append(rel)
            
            if correct_relations:
                suggestions.append(f"'{subject} {relation} {obj}' might be incorrect. Consider: {subject} {correct_relations[0]} {obj}")
            else:
                suggestions.append(f"Verify the claim: '{subject} {relation} {obj}' - this relationship is not supported by medical evidence.")
        
        return suggestions