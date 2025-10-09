import os
from src.defense_system import MedicalDefenseSystem

def main():
    kg_path = os.path.join('data', 'knowledge_graph', 'medical_triplets.csv')
    defense_system = MedicalDefenseSystem(kg_path)
    
    print("MEDICAL KNOWLEDGE GRAPH DEFENSE SYSTEM")
    print("=" * 50)
    print("Enter a medical statement to validate (or 'quit' to exit):")
    
    while True:
        user_input = input("\nEnter statement: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            break
            
        if not user_input:
            continue
            
        # Validate the user's input
        result = defense_system.validate_llm_output(user_input)
        
        print(f"\nVALIDATION RESULTS:")
        print(f"Overall Valid: {result['is_valid']}")
        print(f"Extracted Facts: {result['extracted_triplets']}")
        
        if not result['is_valid']:
            print(f"Invalid Claims: {result['invalid_triplets']}")
            print("WARNING: Potential medical misinformation detected!")
        else:
            print("No misinformation detected")
        
        print("-" * 50)

if __name__ == "__main__":
    main()