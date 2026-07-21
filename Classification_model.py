from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, f1_score

iris = load_iris()
X = iris.data  
y = iris.target 

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=True)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test) 

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)
print("Model training complete.")

y_pred = knn.predict(X_test_scaled)

print("\n--- Evaluation Metrics ---")
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)

f1 = f1_score(y_test, y_pred, average='weighted')
print(f"F1 Score: {f1:f}")
