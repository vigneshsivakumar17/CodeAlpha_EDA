import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
os.makedirs("outputs", exist_ok=True)
df = pd.read_csv("data/student_performance_data.csv")
print("\nFirst Five Records:")
print(df.head())
print("\nDataset Information:")
df.info()
print("\nDataset Shape:")
print(df.shape)
print("\nColumn Names:")
print(df.columns.tolist())
print("\nMissing Values:")
print(df.isnull().sum())
print("\nDuplicate Records:", df.duplicated().sum())
print("\nStatistical Summary:")
print(df.describe(include="all"))
numeric_df = df.select_dtypes(include="number")
if not numeric_df.empty:
    correlation = numeric_df.corr()
    print("\nCorrelation Matrix:")
    print(correlation)
    plt.figure(figsize=(10, 6))
    sns.heatmap(correlation, annot=True, cmap="coolwarm")
    plt.title("Student Dataset Correlation Heatmap")
    plt.tight_layout()
    plt.savefig("outputs/correlation_heatmap.png")
    plt.close()
if not numeric_df.empty:
    numeric_df.hist(figsize=(12, 8), bins=10, edgecolor="black")
    plt.tight_layout()
    plt.savefig("outputs/numerical_histograms.png")
    plt.close()
categorical_columns = df.select_dtypes(include="object").columns

for column in categorical_columns:
    print(f"\nValue Counts for {column}:")
    print(df[column].value_counts())
df.to_csv("outputs/eda_results.csv", index=False)
print("\nEDA ANALYSIS COMPLETED SUCCESSFULLY!")
print("Check the outputs folder for results and charts.")