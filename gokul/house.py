# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Step 1: Load dataset
# Example dataset (you can replace with your CSV)
data = pd.DataFrame({
    'Area': [1200, 1500, 800, 2000, 1800],
    'Bedrooms': [3, 4, 2, 5, 4],
    'Bathrooms': [2, 3, 1, 4, 3],
    'Price': [4500000, 6000000, 3000000, 8000000, 7000000]
})

# Step 2: Split features and target
X = data[['Area', 'Bedrooms', 'Bathrooms']]
y = data['Price']

# Step 3: Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 4: Train Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 5: Predict
y_pred = model.predict(X_test)

# Step 6: Evaluate
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Predicted Prices:", y_pred)
print("Mean Absolute Error:", mae)
print("R² Score:", r2)