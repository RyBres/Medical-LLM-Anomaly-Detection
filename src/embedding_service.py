import re
from typing import List, Tuple
from config import KG_SETTINGS

class EmbeddingService:
    def __init__(self):
        print("Loaded simple text matching")
    
    def find_similar_concepts(self, query: str, concepts: List[str], top_k: int = 3) -> List[Tuple[str, float]]:
        """Find similar concepts using simple text matching"""
        if not concepts:
            return []
        
        # Simple word overlap scoring
        query_words = set(query.lower().split())
        matches = []
        
        for concept in concepts:
            concept_words = set(concept.lower().split())
            
            # Calculate simple Jaccard similarity
            intersection = len(query_words.intersection(concept_words))
            union = len(query_words.union(concept_words))
            
            if union > 0:
                similarity = intersection / union
            else:
                similarity = 0.0
                
            matches.append((concept, similarity))
        
        # Sort by similarity and return top_k
        matches.sort(key=lambda x: x[1], reverse=True)
        return matches[:top_k]
    
    def encode_text(self, texts: List[str]):
        return None
    
    def create_faiss_index(self, vectors):
        return None