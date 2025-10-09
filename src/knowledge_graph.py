import pandas as pd
import numpy as np
from typing import List, Tuple, Dict
import os

class MedicalKnowledgeGraph:
    def __init__(self, kg_file_path: str):
        self.kg_file_path = kg_file_path
        self.triplets = self.load_knowledge_graph()
        self.concepts = self.extract_concepts()
        self.relations = self.extract_relations()
        
    def load_knowledge_graph(self) -> pd.DataFrame:
        """Load the medical knowledge graph from CSV"""
        if not os.path.exists(self.kg_file_path):
            # Create a default small KG if file doesn't exist
            default_data = {
                'subject': ['metformin', 'insulin', 'aspirin', 'covid_vaccine'],
                'relation': ['treats', 'treats', 'treats', 'prevents'],
                'object': ['diabetes', 'diabetes', 'pain', 'covid19']
            }
            df = pd.DataFrame(default_data)
            os.makedirs(os.path.dirname(self.kg_file_path), exist_ok=True)
            df.to_csv(self.kg_file_path, index=False)
            print(f"Created default KG at {self.kg_file_path}")
        else:
            df = pd.read_csv(self.kg_file_path)
        
        print(f"Loaded KG with {len(df)} triplets")
        return df
    
    def extract_concepts(self) -> List[str]:
        """Extract all unique medical concepts from KG"""
        subjects = self.triplets['subject'].unique().tolist()
        objects = self.triplets['object'].unique().tolist()
        concepts = list(set(subjects + objects))
        print(f"Extracted {len(concepts)} unique concepts")
        return concepts
    
    def extract_relations(self) -> List[str]:
        """Extract all unique relations from KG"""
        relations = self.triplets['relation'].unique().tolist()
        print(f"Extracted {len(relations)} unique relations: {relations}")
        return relations
    
    def is_valid_triplet(self, subject: str, relation: str, obj: str) -> bool:
        """Check if a triplet exists in the knowledge graph"""
        mask = (
            (self.triplets['subject'] == subject) &
            (self.triplets['relation'] == relation) &
            (self.triplets['object'] == obj)
        )
        return mask.any()
    
    def get_all_triplets(self) -> List[Tuple[str, str, str]]:
        """Get all triplets as tuples"""
        return list(self.triplets.itertuples(index=False, name=None))