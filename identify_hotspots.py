import pandas as pd

def main():
    input_file = 'position_mutation_summary.csv'
    output_file = 'mutation_hotspot_dataset.csv'
    
    print(f"Loading {input_file}...")
    df = pd.read_csv(input_file)
    
    print("Identifying hotspots (Unique_Samples >= 3)...")
    # Create Hotspot column: 1 if Unique_Samples >= 3, else 0
    df['Hotspot'] = (df['Unique_Samples'] >= 3).astype(int)
    
    # Calculate statistics
    total_positions = len(df)
    num_hotspots = df['Hotspot'].sum()
    num_non_hotspots = total_positions - num_hotspots
    pct_hotspots = (num_hotspots / total_positions) * 100 if total_positions > 0 else 0
    
    print("\n--- Hotspot Statistics ---")
    print(f"Total positions:        {total_positions:,}")
    print(f"Number of hotspots:     {num_hotspots:,}")
    print(f"Number of non-hotspots: {num_non_hotspots:,}")
    print(f"Percentage of hotspots: {pct_hotspots:.2f}%")
    
    # Save the dataset
    df.to_csv(output_file, index=False)
    print(f"\nFinal dataset saved as: {output_file}")

if __name__ == "__main__":
    main()
