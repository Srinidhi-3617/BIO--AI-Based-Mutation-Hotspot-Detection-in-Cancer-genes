import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, 
    recall_score, f1_score, roc_auc_score, confusion_matrix,
    matthews_corrcoef, average_precision_score, precision_recall_curve, roc_curve, auc
)

def main():
    train_file = 'train_dataset.csv'
    test_file = 'test_dataset.csv'
    
    print(f"Loading datasets...")
    train_df = pd.read_csv(train_file)
    test_df = pd.read_csv(test_file)
    
    # 1. Separate features and target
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
    
    X_train = train_df[feature_cols]
    y_train = train_df[target_col]
    X_test = test_df[feature_cols]
    y_test = test_df[target_col]
    
    # 2. Calculate class imbalance weight
    num_hotspots = y_train.sum()
    num_non_hotspots = len(y_train) - num_hotspots
    scale_pos_weight = num_non_hotspots / num_hotspots
    
    print(f"Calculated scale_pos_weight: {scale_pos_weight:.2f}")
    
    # 3. Initialize XGBClassifier
    model = XGBClassifier(
        max_depth=6,
        learning_rate=0.1,
        n_estimators=300,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        eval_metric="logloss",
        use_label_encoder=False
    )
    
    # 4. Train the model
    print("Training XGBoost classifier...")
    model.fit(X_train, y_train)
    
    # Save the trained model
    print("Saving the model...")
    joblib.dump(model, 'xgboost_model.pkl')
    print("Model saved as 'xgboost_model.pkl'")
    
    # 5. Predict on the test dataset
    print("Making predictions on test set...")
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    # 6. Evaluation Metrics
    accuracy = accuracy_score(y_test, y_pred)
    balanced_acc = balanced_accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)
    mcc = matthews_corrcoef(y_test, y_pred)
    
    # Specificity = TN / (TN + FP)
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp)
    
    # --- Results Summary Table ---
    results_data = {
        'Metric': ['Accuracy', 'Balanced Accuracy', 'Precision', 'Recall', 'Specificity', 'F1 Score', 'ROC AUC', 'PR AUC', 'MCC'],
        'Value': [accuracy, balanced_acc, precision, recall, specificity, f1, roc_auc, pr_auc, mcc]
    }
    results_df = pd.DataFrame(results_data)
    
    print("\n--- Results Summary Table ---")
    print(results_df.to_string(index=False, formatters={'Value': '{:,.4f}'.format}))
    
    print("\nConfusion Matrix:")
    print(cm)
    
    # 7. Visualizations
    print("\nGenerating visualizations...")
    
    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.savefig('roc_curve.png')
    plt.close()
    
    # Precision-Recall Curve
    precision_pts, recall_pts, _ = precision_recall_curve(y_test, y_proba)
    plt.figure(figsize=(8, 6))
    plt.plot(recall_pts, precision_pts, color='green', lw=2, label=f'PR curve (AUC = {pr_auc:.4f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend(loc="upper right")
    plt.grid(alpha=0.3)
    plt.savefig('pr_curve.png')
    plt.close()
    
    print("Visualizations saved as 'roc_curve.png' and 'pr_curve.png'.")

    # 8. Feature Importance
    print("\n--- Feature Importance ---")
    importances = model.feature_importances_
    feat_importances = pd.Series(importances, index=feature_cols).sort_values(ascending=False)
    for feat, val in feat_importances.items():
        print(f"{feat:22}: {val:.4f}")

    # 9. Complete Evaluation Report
    print("\n" + "="*40)
    print("       COMPLETE EVALUATION REPORT")
    print("="*40)
    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Balanced Accuracy: {balanced_acc:.4f}")
    print(f"Precision:         {precision:.4f}")
    print(f"Recall:            {recall:.4f}")
    print(f"F1 Score:          {f1:.4f}")
    print(f"ROC AUC:           {roc_auc:.4f}")
    print(f"PR AUC (Avg Prec): {pr_auc:.4f}")
    print(f"Specificity:       {specificity:.4f}")
    print(f"MCC:               {mcc:.4f}")
    print("="*40)

if __name__ == "__main__":
    main()
