import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
df = pd.read_csv("dataset/train.csv")

print("Dataset Loaded Successfully!")

# Show first 5 rows
print(df.head())

# Dataset Information
print("\nDataset Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns)

print("\nDataset Info:")
print(df.info())

# ==============================
# 1. Age Distribution

plt.figure(figsize=(8,5))

sns.histplot(
    df["Age"],
    bins=20,
    kde=True
)

plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Passengers")

plt.savefig("images/age_distribution.png")

plt.close()


# ==============================
# 2. Survival Count

plt.figure(figsize=(6,4))

sns.countplot(
    x="Survived",
    data=df
)

plt.title("Survival Count")

plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Passengers")

plt.savefig("images/survival_count.png")

plt.close()


# ==============================
# 3. Gender Distribution

plt.figure(figsize=(6,4))

sns.countplot(
    x="Sex",
    data=df
)

plt.title("Gender Distribution")

plt.savefig("images/gender_distribution.png")

plt.close()


# ==============================
# 4. Passenger Class

plt.figure(figsize=(6,4))

sns.countplot(
    x="Pclass",
    data=df
)

plt.title("Passenger Class Distribution")

plt.savefig("images/passenger_class.png")

plt.close()


# ==============================
# 5. Survival by Gender

plt.figure(figsize=(7,5))

sns.countplot(
    x="Sex",
    hue="Survived",
    data=df
)

plt.title("Survival by Gender")

plt.savefig("images/survival_by_gender.png")

plt.close()


# ==============================
# 6. Survival by Class

plt.figure(figsize=(7,5))

sns.countplot(
    x="Pclass",
    hue="Survived",
    data=df
)

plt.title("Survival by Passenger Class")

plt.savefig("images/survival_by_class.png")

plt.close()


# ==============================
# 7. Fare Distribution

plt.figure(figsize=(8,5))

sns.histplot(
    df["Fare"],
    bins=30,
    kde=True
)

plt.title("Fare Distribution")

plt.savefig("images/fare_distribution.png")

plt.close()


# ==============================
# 8. Age Boxplot

plt.figure(figsize=(6,4))

sns.boxplot(
    y=df["Age"]
)

plt.title("Age Boxplot")

plt.savefig("images/age_boxplot.png")

plt.close()


# ==============================
# 9. Fare Boxplot

plt.figure(figsize=(6,4))

sns.boxplot(
    y=df["Fare"]
)

plt.title("Fare Boxplot")

plt.savefig("images/fare_boxplot.png")

plt.close()


# ==============================
# 10. Correlation Heatmap

plt.figure(figsize=(8,6))

sns.heatmap(
    df.corr(numeric_only=True),
    annot=True
)

plt.title("Correlation Heatmap")

plt.savefig("images/correlation_heatmap.png")

plt.close()


print("\nAll Visualizations Created Successfully!")