import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# Data
data = {
    'Feature': [
        'Cancer_Type_Count', 
        'Local_Mutation_Density', 
        'Gene_Mutation_Count', 
        'Gene_Position_Count', 
        'AA_Position'
    ],
    'Importance': [
        0.6618, 
        0.2385, 
        0.0245, 
        0.0216, 
        0.0184
    ]
}

df = pd.DataFrame(data)

# Sort features by importance (highest to lowest)
df = df.sort_values(by='Importance', ascending=False)

# Set the style for a clean, academic look suitable for research papers
sns.set_theme(style="whitegrid", context="paper")
plt.figure(figsize=(10, 6))

# Create horizontal barplot
# Using a nice sequential colormap 'viridis' or a solid color
ax = sns.barplot(x='Importance', y='Feature', data=df, palette='viridis', hue='Feature', dodge=False, legend=False)

# Add labels and title
plt.xlabel('Feature Importance', fontsize=12, fontweight='bold')
plt.ylabel('Features', fontsize=12, fontweight='bold')
plt.title('Feature Importance for Mutation Hotspot Prediction (XGBoost)', fontsize=14, fontweight='bold', pad=15)

# Add value labels next to each bar
for i, v in enumerate(df['Importance']):
    # Add a slight padding to the text placement
    ax.text(v + 0.01, i, f'{v:.4f}', va='center', fontsize=11)

# Ensure the x-axis upper limit accommodates the text labels
plt.xlim(0, max(df['Importance']) * 1.15) 

# Adjust layout to prevent cutoff
plt.tight_layout()

# Save the plot with high resolution
plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')

print("Plot saved successfully as 'feature_importance.png'")
