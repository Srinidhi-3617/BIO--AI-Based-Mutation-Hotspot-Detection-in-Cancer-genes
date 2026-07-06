import pandas as pd
import re

def clean_protein_position(pos):
    """
    Cleans the Protein_position string:
    - Returns None for missing or '.'
    - Extracts the first numeric part if it's a range like '123/456'
    """
    if pd.isna(pos) or pos == '.':
        return None
    
    # Extract the first digit sequence found
    match = re.search(r'(\d+)', str(pos))
    if match:
        return int(match.group(1))
    
    return None

def main():
    input_file = 'pan_cancer_mutations.csv'
    output_file = 'position_mutation_summary.csv'
    
    print(f"Loading {input_file}...")
    df = pd.read_csv(input_file, low_memory=False)
    
    print("Cleaning Protein_position and creating AA_Position...")
    # Apply cleaning function
    df['AA_Position'] = df['Protein_position'].apply(clean_protein_position)
    
    # Remove rows where AA_Position is missing
    df = df.dropna(subset=['AA_Position'])
    
    # Convert AA_Position to integer
    df['AA_Position'] = df['AA_Position'].astype(int)
    
    print("Grouping by position and calculating metrics...")
    # Group by Hugo_Symbol, Chromosome, and AA_Position
    summary_df = df.groupby(['Hugo_Symbol', 'Chromosome', 'AA_Position']).agg(
        Mutation_Frequency=('Tumor_Sample_Barcode', 'count'),
        Unique_Samples=('Tumor_Sample_Barcode', 'nunique'),
        Cancer_Type_Count=('Cancer_Type', 'nunique')
    ).reset_index()
    
    # Sort by Mutation_Frequency descending
    summary_df = summary_df.sort_values(by='Mutation_Frequency', ascending=False)
    
    # Statistics
    total_positions = len(summary_df)
    print(f"\nTotal positions: {total_positions}")
    
    print("\nTop 20 most mutated positions:")
    print(summary_df.head(20).to_string(index=False))
    
    # Save the result
    summary_df.to_csv(output_file, index=False)
    print(f"\nPosition-level summary saved as: {output_file}")

if __name__ == "__main__":
    main()
