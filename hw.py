# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Import dataset
data = pd.read_csv("Bestsellers with categories.csv")

# Display first 5 rows
print(data.head())

# 1. Check for null values
print("\nNull Values:")
print(data.isnull().sum())

# 2. Handle missing values (if any)
data = data.fillna(method='ffill')

# 3. Find the frequency of Genre
print("\nFrequency of Genre:")
print(data['Genre'].value_counts())

# 4. Find the median value of Genre

genre_categories = ['Fiction', 'Non Fiction']

data['Genre'] = pd.Categorical(
    data['Genre'],
    categories=genre_categories,
    ordered=True
)

median_index = int(np.median(data['Genre'].cat.codes))
median_genre = genre_categories[median_index]

print("\nMedian Genre:", median_genre)

# 5. Bar Chart for Genre
plt.figure(figsize=(6,4))
sns.countplot(x='Genre', data=data)
plt.title("Genre Count")
plt.show()

# Pie Chart for Genre
data['Genre'].value_counts().plot(
    kind='pie',
    autopct='%1.1f%%',
    figsize=(6,6)
)
plt.title("Genre Distribution")
plt.ylabel("")
plt.show()

# 6. Create a new dataframe with numerical features
num_data = data.select_dtypes(include=np.number)

print("\nNumerical Features:")
print(num_data.head())

# Boxplot
plt.figure(figsize=(10,6))
sns.boxplot(data=num_data)
plt.xticks(rotation=45)
plt.title("Boxplot of Numerical Features")
plt.show()

# 7. Standardization
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

scaled_data = pd.DataFrame(
    scaler.fit_transform(num_data),
    columns=num_data.columns
)

print("\nStandardized Data:")
print(scaled_data.head())