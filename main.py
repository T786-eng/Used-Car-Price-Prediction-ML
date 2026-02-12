import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# 1. Load the dataset
df = pd.read_csv('used_cars.csv')

# 2. Data Cleaning
# Clean 'milage' (remove ' mi.' and ',')
df['milage'] = df['milage'].str.replace(' mi.', '', regex=False).str.replace(',', '', regex=False).astype(float)
# Clean 'price' (remove '$' and ',')
df['price'] = df['price'].str.replace('$', '', regex=False).str.replace(',', '', regex=False).astype(float)

# Fill missing values
df['fuel_type'] = df['fuel_type'].fillna('Unknown')
df['accident'] = df['accident'].fillna('None reported')

# Feature Engineering: Calculate Car Age
df['age'] = 2024 - df['model_year']

# 3. Exploratory Data Analysis (Visualization)
# Save Price Distribution
sns.histplot(df['price'], bins=30, kde=True)
plt.title('Distribution of Car Prices')
plt.savefig('price_distribution.png')
plt.close()

# Save Mileage vs Price
sns.scatterplot(x='milage', y='price', data=df)
plt.title('Milage vs Price')
plt.savefig('milage_vs_price.png')
plt.close()

# Save Correlation Heatmap
num_df = df.select_dtypes(include=[np.number])
sns.heatmap(num_df.corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.savefig('correlation_heatmap.png')
plt.close()

# 4. Preprocessing for Machine Learning
# Selecting primary features
features = ['brand', 'milage', 'fuel_type', 'transmission', 'accident', 'age']
X = df[features].copy()
y = df['price']

# Encode 'accident' to binary (1 for accident reported, 0 for none)
X['accident'] = X['accident'].apply(lambda x: 1 if 'accident' in str(x).lower() else 0)

# One-hot encode categorical columns (brand, fuel, transmission)
X = pd.get_dummies(X, columns=['brand', 'fuel_type', 'transmission'], drop_first=True)

# 5. Split and Train Model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 6. Evaluation
y_pred = model.predict(X_test)
print(f"Mean Absolute Error: ${mean_absolute_error(y_test, y_pred):,.2f}")
print(f"R2 Score: {r2_score(y_test, y_pred):.4f}")

# Save the cleaned data for future use
df.to_csv('cleaned_used_cars.csv', index=False)