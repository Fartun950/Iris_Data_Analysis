# script.py
# Data Analysis and Visualization Assignment using Iris dataset

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# -----------------------------
# Task 1: Load and Explore Dataset
# -----------------------------
try:
    iris = load_iris(as_frame=True)
    df = iris.frame
    df['species'] = df['target'].map(dict(enumerate(iris.target_names)))

    print("✅ Dataset loaded successfully!\n")

    # Show first few rows
    print("First 5 rows of dataset:")
    print(df.head(), "\n")

    # Dataset info
    print("Dataset Info:")
    print(df.info(), "\n")

    # Check for missing values
    print("Missing Values:")
    print(df.isnull().sum(), "\n")

    # Drop missing values (not needed for Iris, but good practice)
    df = df.dropna()

except FileNotFoundError:
    print("⚠️ File not found. Please check dataset path.")
except Exception as e:
    print(f"⚠️ An error occurred: {e}")

# -----------------------------
# Task 2: Basic Data Analysis
# -----------------------------
print("\nDescriptive Statistics:")
print(df.describe(), "\n")

print("Average values per species:")
grouped = df.groupby('species').mean(numeric_only=True)
print(grouped, "\n")

print("🔎 Finding: Iris-setosa generally has smaller petal length/width compared to other species.\n")

# -----------------------------
# Task 3: Data Visualizations
# -----------------------------
sns.set(style="whitegrid")

# 1. Line chart (cumulative sepal length trend)
plt.figure(figsize=(8, 5))
df['cumulative_sepal_length'] = df['sepal length (cm)'].cumsum()
plt.plot(df.index, df['cumulative_sepal_length'], label='Cumulative Sepal Length', color='blue')
plt.title("Line Chart: Cumulative Sepal Length over Index")
plt.xlabel("Index")
plt.ylabel("Cumulative Sepal Length (cm)")
plt.legend()
plt.show()

# 2. Bar chart: Average petal length per species
plt.figure(figsize=(8, 5))
sns.barplot(data=df, x='species', y='petal length (cm)', estimator='mean', errorbar=None)
plt.title("Bar Chart: Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# 3. Histogram of sepal width
plt.figure(figsize=(8, 5))
plt.hist(df['sepal width (cm)'], bins=15, color='purple', edgecolor='black')
plt.title("Histogram: Sepal Width Distribution")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter plot: Sepal length vs Petal length
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x='sepal length (cm)', y='petal length (cm)', hue='species', palette='deep')
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()
