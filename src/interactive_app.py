import os
import sys
from typing import Dict

# Add parent directory to path to import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.defense_system import MedicalDefenseSystem

class MedicalFactChecker:
    def __init__(self):
        kg_path = os.path.join('data', 'knowledge_graph', 'medical_triplets.csv')
        self.defense_system = MedicalDefenseSystem(kg_path)
    
    def check_statement(self, text: str) -> Dict:
        """Check a single statement and return results"""
        result = self.defense_system.classify_statement(text)
        
        return {
            'input': text,
            'verdict': result['status'],
            'details': result,
            'is_safe': result['status'] == 'VALID'
        }
    
    def interactive_mode(self):
        print("MEDICAL FACT CHECKER")
        print("=" * 60)
        print("Enter medical statements to check their accuracy.")
        print("Examples:")
        print("  - 'Metformin treats diabetes'")
        print("  - 'Smoking improves lung health'")
        print("  - 'COVID vaccine prevents infection'")
        print("  - 'Aspirin causes diabetes'")
        print("Type 'quit' to exit\n")
        
        while True:
            try:
                user_input = input("\nEnter medical statement: ").strip()
                
                if user_input.lower() in ['quit', 'exit', 'q']:
                    print("Thank you for using Medical Fact Checker!")
                    break
                    
                if not user_input:
                    continue
                
                print("Analyzing...")
                result = self.check_statement(user_input)
                
                self._display_results(result)
                
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
            except Exception as e:
                print(f"Error processing statement: {e}")
    
    def _display_results(self, result: Dict):
        print("\n" + "=" * 60)
        print(f"INPUT: {result['input']}")
        print(f"VERDICT: {result['verdict']}")
        print(f"SAFE TO SHARE: {'Yes' if result['is_safe'] else 'No'}")
        
        details = result['details']
        
        if details.get('extracted_facts'):
            print(f"IDENTIFIED FACTS: {details['extracted_facts']}")
        
        if not result['is_safe']:
            print("ISSUES FOUND:")
            for claim in details.get('invalid_claims', []):
                print(f"   • {claim[0]} {claim[1]} {claim[2]}")
            
            if details.get('suggestions'):
                print("SUGGESTIONS:")
                for suggestion in details['suggestions']:
                    print(f"   • {suggestion}")
        
        print("=" * 60)

# Run the interactive app
if __name__ == "__main__":
    checker = MedicalFactChecker()
    checker.interactive_mode()