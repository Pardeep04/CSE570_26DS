# 🟦 RandomizedSearchCV and GridSearchCV

> 🎯 **Learning objective:** Understand random hyperparameter search, its Python implementation, and its difference from GridSearchCV.

---

## 🟣 1. RandomizedSearchCV

**Definition:** RandomizedSearchCV is a hyperparameter tuning technique that randomly samples a specified number of hyperparameter combinations, evaluates them using cross-validation, and selects the combination with the best average validation score.

It is available in `sklearn.model_selection`.

🔹 Unlike GridSearchCV, it does not necessarily evaluate every possible combination.

## 🟠 2. Example: KNN Classifier

```python
param_dist = {
    'n_neighbors': [3, 5, 7, 9],
    'weights': ['uniform', 'distance']
}
```

- `n_neighbors`: Number of nearest neighbors.
- `uniform`: All neighbors have equal importance.
- `distance`: Closer neighbors have more importance.
- Total possible combinations = 4 × 2 = **8**.

Suppose `n_iter=3`. RandomizedSearchCV randomly selects three combinations.

| K | Weights | Selected? | Mean CV accuracy |
|---:|---|:---:|---:|
| 3 | uniform | ⚪ No | — |
| 3 | distance | 🔵 Yes | 92% |
| 5 | uniform | ⚪ No | — |
| 5 | distance | ⚪ No | — |
| 7 | uniform | 🟢 Yes | **98%** |
| 7 | distance | ⚪ No | — |
| 9 | uniform | ⚪ No | — |
| 9 | distance | 🔵 Yes | 94% |

🏆 **Best sampled combination:** `n_neighbors=7`, `weights='uniform'`.

> These selections and accuracy values are illustrative, not actual execution results. An untested combination could perform better.

---

## 🔵 3. GridSearchCV vs RandomizedSearchCV

| GridSearchCV | RandomizedSearchCV |
|---|---|
| 🟦 🟦 🟦 🟦 | ⬜ 🟦 ⬜ ⬜ |
| 🟦 🟦 🟦 🟦 | 🟦 ⬜ ⬜ 🟦 |
| All 8 combinations | Only 3 sampled combinations |

🟦 Evaluated combination · ⬜ Not evaluated

| Feature | GridSearchCV | RandomizedSearchCV |
|---|---|---|
| Search method | Exhaustive search | Random sampling |
| Combinations evaluated | All specified combinations | Specified number of sampled combinations |
| Important arguments | `param_grid` | `param_distributions`, `n_iter` |
| Execution time | Generally higher for large grids | Generally lower when fewer combinations are sampled |
| Computational cost | Higher for large grids | Controlled using `n_iter` |
| Best combination in a finite grid | Finds highest CV score in the grid | May miss the highest-scoring combination |
| Suitable for | Small search space | Large search space |
| Cross-validation | Yes | Yes |

### 🧮 Number of trainings

Assume 8 possible combinations, `cv=5` and `n_iter=3` for random search.

| Technique | Combinations | CV trainings | Total with final refit |
|---|---:|---:|---:|
| GridSearchCV | 8 | 8 × 5 = 40 | 41 |
| RandomizedSearchCV | 3 | 3 × 5 = 15 | 16 |

Both techniques refit the best model on the entire training dataset by default.

---

## 🟢 4. Python Code: RandomizedSearchCV using KNN

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

# Load dataset
X, y = load_iris(return_X_y=True)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Create model with feature scaling
model = Pipeline([
    ('scaler', StandardScaler()),
    ('knn', KNeighborsClassifier())
])

# Define hyperparameter values
param_dist = {
    'knn__n_neighbors': [3, 5, 7, 9],
    'knn__weights': ['uniform', 'distance']
}

# Apply RandomizedSearchCV
random_search = RandomizedSearchCV(
    model, param_dist, n_iter=3,
    cv=5, scoring='accuracy', random_state=42
)

# Train model
random_search.fit(X_train, y_train)

# Display best hyperparameters and CV score
print('Best Parameters:', random_search.best_params_)
print('Best CV Accuracy:', random_search.best_score_)

# Evaluate best model on unseen test data
y_pred = random_search.predict(X_test)
print('Test Accuracy:', accuracy_score(y_test, y_pred))
```

### 📌 Important arguments and attributes

| Keyword | Meaning |
|---|---|
| `n_iter=3` | Sample and evaluate three combinations |
| `cv=5` | Five-fold cross-validation |
| `scoring='accuracy'` | Select based on mean validation accuracy |
| `random_state=42` | Makes random sampling reproducible |
| `best_params_` | Best sampled hyperparameter combination |
| `best_score_` | Best mean cross-validation score |
| `best_estimator_` | Best refitted model |

💡 The pipeline fits feature scaling separately within each training fold to prevent data leakage. The `knn__` prefix identifies the KNN step. Test data is reserved for final evaluation.

## 🟡 5. Main difference in code

Using the same `model` and `param_dist` defined above:

**GridSearchCV — evaluate all 8 combinations:**

```python
from sklearn.model_selection import GridSearchCV

grid = GridSearchCV(model, param_dist, cv=5, scoring='accuracy')
grid.fit(X_train, y_train)
```

**RandomizedSearchCV — evaluate only 3 sampled combinations:**

```python
random_search = RandomizedSearchCV(
    model, param_dist, n_iter=3, cv=5,
    scoring='accuracy', random_state=42
)
random_search.fit(X_train, y_train)
```

---

## 🟤 6. Real-life example

Imagine a shop has 100 pairs of shoes.

- 🔵 **GridSearchCV:** Try all 100 pairs and select the best one.
- 🟢 **RandomizedSearchCV:** Randomly try 10 pairs and select the best among those 10.

RandomizedSearchCV saves time but may miss a better pair among the remaining 90.

## 🏆 Quick Summary

> 🔵 **GridSearchCV:** Test every specified combination.
>
> 🟢 **RandomizedSearchCV:** Test randomly sampled combinations.
>
> 🟠 **Cross-validation:** Evaluate each combination on multiple subsets of training data.

**Remember:** Use GridSearchCV for small search spaces and RandomizedSearchCV for large search spaces or limited computational resources.
