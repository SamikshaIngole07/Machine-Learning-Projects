
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.metrics import mean_absolute_error
import numpy as np

# Step 1: Load dataset
df = pd.read_csv("california_housing.csv")

print("Dataset shape:", df.shape)
print(df.head())

# Step 2: Separate features and target
X = df.drop("target", axis=1)
Y = df["target"]

# Step 3: Split dataset
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y,
    test_size=0.2,
    random_state=42
)

# Step 4: Create model
model = DecisionTreeRegressor(
    max_depth=10,
    random_state=42
)

# Step 5: Train model
model.fit(X_train, Y_train)

# Step 6: Make predictions
Y_pred = model.predict(X_test)

# Step 7: Evaluate model
mse = mean_squared_error(Y_test, Y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(Y_test, Y_pred)
r2 = r2_score(Y_test, Y_pred)

print("MSE:", mse)
print("RMSE:", rmse)
print("MAE:", mae)
print("R2 Score:", r2)
