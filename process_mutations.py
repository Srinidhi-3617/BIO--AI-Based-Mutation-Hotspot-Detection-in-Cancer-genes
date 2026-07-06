import pandas as pd
import os

def load_and_process_maf(file_path, cancer_type):
    """
    Loads a TCGA MAF file, filters columns and mutation types, and adds Cancer_Type.
    """
    print(f"Processing {file_path} as {cancer_type}...")
    
    # Define columns to keep
    cols_to_keep = [
        'Hugo_Symbol', 
        'Chromosome', 
        'Start_Position', 
        'Protein_position', 
        'Variant_Classification', 
        'Tumor_Sample_Barcode'
    ]
    
    # Define mutation types to keep
    valid_mutations = [
        'Missense_Mutation', 
        'Nonsense_Mutation', 
        'Frame_Shift_Del', 
        'Frame_Shift_Ins'
    ]
    
    # Load the file
    # Note: MAF files often have comment lines starting with #, pd.read_csv handles this with comment='#'
    df = pd.read_csv(file_path, sep='\t', comment='#', low_memory=False)
    
    # Keep only required columns
    df = df[cols_to_keep]
    
    # Filter for valid mutation types
    df = df[df['Variant_Classification'].isin(valid_mutations)]
    
    # Add Cancer_Type column
    df['Cancer_Type'] = cancer_type
    
    return df

def main():
    # Mapping of filenames to Cancer_Type
    file_mapping = {
        'blca mutations.txt': 'BLCA',
        'breast mutations.txt': 'BRCA',
        'cesc mutations.txt': 'CESC',
        'colon mutations.txt': 'COAD',
        'lung mutations.txt': 'LUAD',
        'melanoma mutations.txt': 'SKCM'
    }
    
    all_dfs = []
    
    for filename, cancer_type in file_mapping.items():
        if os.path.exists(filename):
            df = load_and_process_maf(filename, cancer_type)
            all_dfs.append(df)
        else:
            print(f"Warning: File {filename} not found.")
            
    if not all_dfs:
        print("No files were processed. Exiting.")
        return
        
    # Merge all dataframes
    merged_df = pd.concat(all_dfs, ignore_index=True)
    
    # Statistics
    total_mutations = len(merged_df)
    unique_genes = merged_df['Hugo_Symbol'].nunique()
    unique_samples = merged_df['Tumor_Sample_Barcode'].nunique()
    
    print("\n--- Summary Statistics ---")
    print(f"Total mutations: {total_mutations}")
    print(f"Unique genes: {unique_genes}")
    print(f"Unique samples: {unique_samples}")
    
    # Save the result
    output_file = 'pan_cancer_mutations.csv'
    merged_df.to_csv(output_file, index=False)
    print(f"\nMerged dataset saved as: {output_file}")

if __name__ == "__main__":
    main()
