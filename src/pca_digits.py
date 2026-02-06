import numpy as np
import matplotlib.pyplot as plt
import os

from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Create output directories
os.makedirs("outputs/figures", exist_ok=True)

# STEP 1: Load Dataset
digits = load_digits()

X = digits.data          
y = digits.target
images = digits.images

print("Dataset shape:", X.shape)
print("Labels shape:", y.shape)

# STEP 2: Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("Mean after scaling:", np.mean(X_scaled))
print("Std after scaling:", np.std(X_scaled))

# STEP 3: Apply PCA with multiple components
pca_components = [2, 10, 30, 50]

explained_variance = {}
pca_models = {}
X_pca_transformed = {}

for n in pca_components:
    pca = PCA(n_components=n, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    pca_models[n] = pca
    X_pca_transformed[n] = X_pca
    explained_variance[n] = np.sum(pca.explained_variance_ratio_)

    print(f"PCA with {n} components -> Explained Variance: {explained_variance[n]:.4f}")

# STEP 4: Explained Variance Bar Plot
components = list(explained_variance.keys())
variance_values = list(explained_variance.values())

plt.figure(figsize=(8, 5))
plt.bar(components, variance_values)
plt.xlabel("Number of PCA Components")
plt.ylabel("Total Explained Variance Ratio")
plt.title("Explained Variance for Different PCA Components")
plt.grid(axis='y')

plt.savefig("outputs/figures/explained_variance.png", dpi=300, bbox_inches="tight")
plt.close()

# STEP 4: Cumulative Explained Variance Plot
pca_full = PCA().fit(X_scaled)
cumulative_variance = np.cumsum(pca_full.explained_variance_ratio_)

plt.figure(figsize=(8, 5))
plt.plot(cumulative_variance)
plt.xlabel("Number of Components")
plt.ylabel("Cumulative Explained Variance")
plt.title("Cumulative Explained Variance vs Number of Components")
plt.grid()

plt.savefig("outputs/figures/cumulative_variance.png", dpi=300, bbox_inches="tight")
plt.close()

# STEP 5: Select optimal number of components
optimal_components = 30
# Apply PCA with optimal components
pca_optimal = PCA(n_components=optimal_components, random_state=42)
X_reduced = pca_optimal.fit_transform(X_scaled)

print("Original feature shape:", X.shape)
print("Reduced feature shape:", X_reduced.shape)
np.save("outputs/X_reduced.npy", X_reduced)

# STEP 6: Train-test split
X_train_orig, X_test_orig, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

X_train_pca, X_test_pca, _, _ = train_test_split(
    X_reduced, y, test_size=0.2, random_state=42, stratify=y
)

# Logistic Regression on original data
lr_original = LogisticRegression(max_iter=2000)
lr_original.fit(X_train_orig, y_train)

y_pred_orig = lr_original.predict(X_test_orig)
accuracy_original = accuracy_score(y_test, y_pred_orig)

print(f"Accuracy on original dataset: {accuracy_original:.4f}")

# Logistic Regression on PCA-reduced data
lr_pca = LogisticRegression(max_iter=2000)
lr_pca.fit(X_train_pca, y_train)

y_pred_pca = lr_pca.predict(X_test_pca)
accuracy_pca = accuracy_score(y_test, y_pred_pca)

print(f"Accuracy on PCA-reduced dataset: {accuracy_pca:.4f}")

os.makedirs("outputs/metrics", exist_ok=True)

with open("outputs/metrics/accuracy_comparison.txt", "w") as f:
    f.write(f"Accuracy on original dataset: {accuracy_original:.4f}\n")
    f.write(f"Accuracy on PCA-reduced dataset: {accuracy_pca:.4f}\n")

# STEP 7: 2D PCA Visualization
pca_2d = PCA(n_components=2, random_state=42)
X_pca_2d = pca_2d.fit_transform(X_scaled)

plt.figure(figsize=(8, 6))

scatter = plt.scatter(
    X_pca_2d[:, 0],
    X_pca_2d[:, 1],
    c=y,
    cmap='tab10',
    alpha=0.7
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("2D PCA Projection of Digits Dataset")
plt.colorbar(scatter, label="Digit Class")

plt.savefig("outputs/figures/pca_2d_scatter.png", dpi=300, bbox_inches="tight")
plt.close()

