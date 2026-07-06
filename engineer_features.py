import pandas as pd
import numpy as np

def calculate_local_density(group):
    """
    Calculates the sum of Mutation_Frequency within +/- 10 amino acids for a gene group.
    """
    # Sort by AA_Position to handle windowing
    group = group.sort_values('AA_Position')
    positions = group['AA_Position'].values
    frequencies = group['Mutation_Frequency'].values
    
    densities = []
    # Use a two-pointer or simple loop since groups are usually small
    # For very large genes, this can be optimized further
    for i, pos in enumerate(positions):
        # Window: [pos - 10, pos + 10]
        mask = (positions >= pos - 10) & (positions <= pos + 10)
        densities.append(frequencies[mask].sum())
        
    group['Local_Mutation_Density'] = densities
    return group

def main():
    input_file = 'mutation_hotspot_dataset.csv'
    output_file = 'ml_ready_dataset.csv'
    
    print(f"Loading {input_file}...")
    df = pd.read_csv(input_file)
    
    print("Calculating Gene-level statistics...")
    # 1. Gene_Mutation_Count: Sum of Mutation_Frequency per Hugo_Symbol
    df['Gene_Mutation_Count'] = df.groupby('Hugo_Symbol')['Mutation_Frequency'].transform('sum')
    
    # 2. Gene_Position_Count: Number of unique AA_Position values per gene
    # (Since the dataset is already at position level, this is just the count of rows per gene)
    df['Gene_Position_Count'] = df.groupby('Hugo_Symbol')['AA_Position'].transform('nunique')
    
    # 3. Relative_Position: AA_Position / max(AA_Position) in that gene
    gene_max_pos = df.groupby('Hugo_Symbol')['AA_Position'].transform('max')
    df['Relative_Position'] = df['AA_Position'] / gene_max_pos
    
    print("Calculating Local_Mutation_Density (+/- 10 AA window)...")
    # 4. Local_Mutation_Density: Number of mutations within +/- 10 amino acids
    # We group by Hugo_Symbol and apply the window sum logic
    df = df.groupby('Hugo_Symbol', group_keys=False).apply(calculate_local_density)
    
    print("Cleaning and selecting columns for ML...")
    # Define columns to keep
    ml_cols = [
        'AA_Position',
        'Chromosome',
        'Mutation_Frequency',
        'Unique_Samples',
        'Cancer_Type_Count',
        'Gene_Mutation_Count',
        'Gene_Position_Count',
        'Local_Mutation_Density',
        'Relative_Position',
        'Hotspot'
    ]
    
    # Keep only the requested columns
    df_ml = df[ml_cols]
    
    # Remove rows with missing values
    initial_count = len(df_ml)
    df_ml = df_ml.dropna()
    final_count = len(df_ml)
    
    if initial_count != final_count:
        print(f"Removed {initial_count - final_count} rows with missing values.")
    
    print(f"\nFinal dataset Statistics:")
    print(f"Total rows: {final_count:,}")
    print(f"Features: {list(df_ml.columns)}")
    
    # Save the dataset
    df_ml.to_csv(output_file, index=False)
    print(f"\nML-ready dataset saved as: {output_file}")

if __name__ == "__main__":
    main()
