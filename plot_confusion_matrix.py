import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

def main():
    # 1. Load the test dataset
    try:
        test_df = pd.read_csv('test_dataset.csv')
    except FileNotFoundError:
        print("Error: 'test_dataset.csv' not found. Please ensure the required dataset is in the current directory.")
        return

    # 2. Separate features and target
    features = [
        'AA_Position',
        'Chromosome',
        'Cancer_Type_Count',
        'Gene_Mutation_Count',
        'Gene_Position_Count',
        'Local_Mutation_Density',
        'Relative_Position'
    ]
    
    target = 'Hotspot'

    # Ensure all required features are in the dataset
    missing_cols = [col for col in features + [target] if col not in test_df.columns]
    if missing_cols:
         print(f"Error: Missing columns in test_dataset.csv: {missing_cols}")
         return

    X_test = test_df[features]
    y_test = test_df[target]

    # 3. Load the trained XGBoost model
    try:
        model = joblib.load('xgboost_model.pkl')
    except FileNotFoundError:
        print("Error: 'xgboost_model.pkl' not found. Please ensure the model file is in the current directory.")
        return

    # 4. Generate predictions
    y_pred = model.predict(X_test)

    # 5. Compute confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    # 6. Plot the confusion matrix
    plt.figure(figsize=(8, 6))
    sns.set_theme(style="white", context="paper") # Clean white background

    # Plot using a clean and readable color map ('Blues')
    ax = sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                     xticklabels=['0 → Non-Hotspot', '1 → Hotspot'], 
                     yticklabels=['0 → Non-Hotspot', '1 → Hotspot'],
                     annot_kws={"size": 14}) # Large and readable text in cells

    # Label axes and add title
    plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
    plt.ylabel('Actual Label', fontsize=12, fontweight='bold')
    plt.title('Confusion Matrix for XGBoost Model', fontsize=14, fontweight='bold', pad=15)

    # Ensure everything fits nicely
    plt.tight_layout()

    # 7. Save output
    output_filename = 'confusion_matrix.png'
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    print(f"Plot saved successfully as '{output_filename}'")

if __name__ == "__main__":
    main()
