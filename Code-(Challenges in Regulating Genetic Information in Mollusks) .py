# -------------------------------------------------------
# 1. Import Required Libraries
# -------------------------------------------------------
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# -------------------------------------------------------
# 2. Load Dataset (Replace with your own CSV later)
# -------------------------------------------------------
# Example dataset (synthetic)
data = pd.DataFrame({
    "gene_A_expression": [12, 18, 5, 25, 30, 14, 7, 28, 16, 22],
    "gene_B_frequency": [3.2, 4.1, 2.5, 5.0, 5.5, 3.4, 2.8, 4.9, 3.6, 4.2],
    "gene_C_mutations": [1, 0, 3, 2, 1, 1, 4, 3, 0, 2],
    "species": ["TypeA","TypeA","TypeB","TypeA","TypeC","TypeB","TypeB","TypeC","TypeA","TypeC"]
})

print("Dataset Preview:")
print(data.head())

# -------------------------------------------------------
# 3. Separate Features and Labels
# -------------------------------------------------------
X = data[["gene_A_expression", "gene_B_frequency", "gene_C_mutations"]]
y = data["species"]

# -------------------------------------------------------
# 4. Train-Test Split
# -------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# -------------------------------------------------------
# 5. Feature Scaling
# -------------------------------------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -------------------------------------------------------
# 6. Train Classification Model (Random Forest)
# -------------------------------------------------------
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# -------------------------------------------------------
# 7. Make Predictions
# -------------------------------------------------------
predictions = model.predict(X_test)

# -------------------------------------------------------
# 8. Evaluate Performance
# -------------------------------------------------------
accuracy = accuracy_score(y_test, predictions)
print(f"\nModel Accuracy: {accuracy:.2f}")

print("\nClassification Report:")
print(classification_report(y_test, predictions))

# -------------------------------------------------------
# 9. Interpretation
# -------------------------------------------------------
print("\nInterpretation:")
print("Model classifies mollusk species based on genetic information.")
print("Higher gene variation = harder classification = actual biological regulation challenge.")