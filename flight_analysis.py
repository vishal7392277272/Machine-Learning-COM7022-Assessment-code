

# ==============================
# 1. IMPORT LIBRARIES
# ==============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ML Libraries
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_percentage_error

# ==============================
# 2. LOAD DATA
# ==============================
df = pd.read_csv("/content/Flight_dataset.csv")

print(df.head())
print(df.info())

# ==============================
# 3. DATA CLEANING
# ==============================
df = df.dropna()

# ==============================
# 4. EDA (EXPLORATORY DATA ANALYSIS)
# ==============================

# ---------- 4.1 Price Distribution ----------
plt.figure()
plt.hist(df['price'], bins=50)
plt.title("Price Distribution")
plt.xlabel("Price")
plt.ylabel("Frequency")
plt.show()

# ---------- 4.2 Price by Class ----------
plt.figure()
sns.boxplot(x='class', y='price', data=df)
plt.title("Price vs Class")
plt.show()

# ---------- 4.3 Price by Airline ----------
plt.figure()
sns.boxplot(x='airline', y='price', data=df)
plt.xticks(rotation=90)
plt.title("Price vs Airline")
plt.show()

# ---------- 4.4 Days Left vs Price ----------
plt.figure()
plt.scatter(df['days_left'], df['price'])
plt.title("Days Left vs Price")
plt.xlabel("Days Left")
plt.ylabel("Price")
plt.show()

# ---------- 4.5 Duration vs Price ----------
plt.figure()
plt.scatter(df['duration'], df['price'])
plt.title("Duration vs Price")
plt.xlabel("Duration")
plt.ylabel("Price")
plt.show()

# ---------- 4.6 Stops vs Price ----------
plt.figure()
sns.boxplot(x='stops', y='price', data=df)
plt.title("Stops vs Price")
plt.show()

# ==============================
# 5. FEATURE ENGINEERING
# ==============================
df_encoded = pd.get_dummies(df, columns=[
    'airline','source_city','departure_time',
    'stops','arrival_time','destination_city','class'
], drop_first=True)

X = df_encoded.drop(['price','flight'], axis=1)
y = df_encoded['price']

# ==============================
# 6. TRAIN TEST SPLIT
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==============================
# 7. MODEL TRAINING
# ==============================
lr = LinearRegression()
rf = RandomForestRegressor(n_estimators=30, random_state=42)

lr.fit(X_train, y_train)
rf.fit(X_train, y_train)

# ==============================
# 8. MODEL EVALUATION
# ==============================
def evaluate(model, name):
    pred = model.predict(X_test)

    r2 = r2_score(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    mape = mean_absolute_percentage_error(y_test, pred)

    print(f"\n{name} Results:")
    print("R2 Score:", r2)
    print("RMSE:", rmse)
    print("MAPE:", mape)

    return pred

lr_pred = evaluate(lr, "Linear Regression")
rf_pred = evaluate(rf, "Random Forest")

# ==============================
# 9. MODEL COMPARISON GRAPH
# ==============================
models = ['Linear Regression', 'Random Forest']
r2_scores = [
    r2_score(y_test, lr_pred),
    r2_score(y_test, rf_pred)
]

plt.figure()
plt.bar(models, r2_scores)
plt.title("Model Comparison (R2 Score)")
plt.ylabel("R2 Score")
plt.show()

# ==============================
# 10. ACTUAL vs PREDICTED GRAPH
# ==============================

# Linear Regression
plt.figure()
plt.scatter(y_test, lr_pred)
plt.title("Actual vs Predicted (Linear Regression)")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.show()

# Random Forest
plt.figure()
plt.scatter(y_test, rf_pred)
plt.title("Actual vs Predicted (Random Forest)")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.show()

# ==============================
# 11. ERROR DISTRIBUTION
# ==============================

# Linear Regression Error
plt.figure()
plt.hist(y_test - lr_pred, bins=50)
plt.title("Error Distribution (Linear Regression)")
plt.show()

# Random Forest Error
plt.figure()
plt.hist(y_test - rf_pred, bins=50)
plt.title("Error Distribution (Random Forest)")
plt.show()

# ==============================
# 12. FEATURE IMPORTANCE (IMPORTANT)
# ==============================
importances = rf.feature_importances_
features = X.columns

feat_df = pd.DataFrame({
    'Feature': features,
    'Importance': importances
}).sort_values(by='Importance', ascending=False).head(10)

plt.figure()
plt.barh(feat_df['Feature'], feat_df['Importance'])
plt.title("Top 10 Important Features (Random Forest)")
plt.gca().invert_yaxis()
plt.show()