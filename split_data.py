import pandas as pd
from sklearn.model_selection import train_test_split

def encode_chromosome(chrom):
    """
    Encodes chromosome strings as numeric values.
    """
    c = str(chrom).upper().replace('CHR', '')
    mapping = {'X': 23, 'Y': 24, 'M': 25, 'MT': 25}
    if c in mapping:
        return mapping[c]
    try:
        return int(c)
    except ValueError:
        return 0

def main():
    input_file = 'ml_ready_dataset.csv'
    train_file = 'train_dataset.csv'
    test_file = 'test_dataset.csv'
    
    print(f"Loading {input_file}...")
    df = pd.read_csv(input_file)
    
    # 1. Define Features and Target
    target_col = 'Hotspot'
    feature_cols = [
        'AA_Position',
        'Chromosome',
        'Cancer_Type_Count',
        'Gene_Mutation_Count',
        'Gene_Position_Count',
        'Local_Mutation_Density',
        'Relative_Position'
    ]
    
    # Check if all columns exist
    missing_cols = [c for c in feature_cols + [target_col] if c not in df.columns]
    if missing_cols:
        print(f"Error: Missing columns in dataset: {missing_cols}")
        return

    # 2. Encode Chromosome as numeric
    print("Encoding Chromosome as numeric...")
    df['Chromosome'] = df['Chromosome'].apply(encode_chromosome)
    
    # 3. Stratified train-test split
    print("Performing stratified train-test split (80/20)...")
    X = df[feature_cols]
    y = df[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    
    # 4. Combine back into datasets
    train_df = pd.concat([X_train, y_train], axis=1)
    test_df = pd.concat([X_test, y_test], axis=1)
    
    # 5. Save files
    print(f"Saving {train_file} and {test_file}...")
    train_df.to_csv(train_file, index=False)
    test_df.to_csv(test_file, index=False)
    
    # 6. Print Statistics
    print("\n--- Split Statistics ---")
    print(f"Training rows:          {len(train_df):,}")
    print(f"Test rows:              {len(test_df):,}")
    print(f"Hotspot count (Train):  {y_train.sum():,}")
    print(f"Hotspot count (Test):   {y_test.sum():,}")
    
    # Verify stratification
    train_ratio = y_train.mean() * 100
    test_ratio = y_test.mean() * 100
    print(f"Hotspot % (Train):      {train_ratio:.2f}%")
    print(f"Hotspot % (Test):       {test_ratio:.2f}%")

if __name__ == "__main__":
    main()
