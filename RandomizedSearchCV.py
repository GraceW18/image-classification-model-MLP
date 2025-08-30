import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import RandomizedSearchCV
from collections import defaultdict
from scipy.stats import uniform, randint

# Load and normalize data
train_data = pd.read_csv('sign_mnist_13bal_train.csv')
X_train = train_data.drop('class', axis=1) / 255.0
y_train = train_data['class']
test_data = pd.read_csv('sign_mnist_13bal_test.csv')
X_test = test_data.drop('class', axis=1) / 255.0
y_test = test_data['class']

# Define base model
mlp = MLPClassifier(max_iter=3000, random_state=42)

# Define hyperparameter distributions for randomized search
param_dist = {
    'hidden_layer_sizes': [(128,), (256,), (128, 64), (256, 128, 64)],
    'activation': ['relu', 'tanh'],
    'alpha': uniform(1e-6, 1e-3),
    'learning_rate_init': uniform(1e-4, 1e-2),
    'solver': ['adam'],  # Can add 'sgd' if desired
    'tol': [1e-5, 1e-4, 1e-3]
}

# Setup RandomizedSearchCV
random_search = RandomizedSearchCV(
    estimator=mlp,
    param_distributions=param_dist,
    n_iter=30,              # number of parameter settings sampled
    cv=3,                   # 3-fold cross-validation
    scoring='accuracy',
    verbose=2,
    random_state=42,
    n_jobs=-1               # parallelize if possible
)

# Perform randomized hyperparameter search
random_search.fit(X_train, y_train)

print(f"Best CV Score: {random_search.best_score_:.4f}")
print(f"Best Parameters: {random_search.best_params_}")

# Use the best estimator to predict test set
best_model = random_search.best_estimator_
y_pred_train = best_model.predict(X_train)
y_pred = best_model.predict(X_test)

# Accuracy and per-class accuracy calculations
correct_counts = defaultdict(int)
total_counts = defaultdict(int)
overall_correct = 0

for true, pred in zip(y_test, y_pred):
    total_counts[true] += 1
    if true == pred:
        correct_counts[true] += 1
        overall_correct += 1

total_counts_training = 0
correct_counts_training = 0
for true, pred in zip(y_train, y_pred_train):
    total_counts_training += 1
    if true == pred:
        correct_counts_training += 1

for class_id in sorted(total_counts.keys()):
    accuracy = correct_counts[class_id] / total_counts[class_id] * 100
    print(f"Accuracy for class {class_id}: {accuracy:3.0f}%")
print("----------")

overall_accuracy = overall_correct / len(y_test) * 100
print(f"Overall Test Accuracy: {overall_accuracy:3.1f}%")
overall_training_accuracy = correct_counts_training / total_counts_training * 100
print(f"Overall Training Accuracy: {overall_training_accuracy:3.1f}%")

conf_matrix = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
for i, row in enumerate(conf_matrix):
    print(f"Class {i}:", " ".join(f"{num:5d}" for num in row))

print("Based on the confusion matrix, the model most often misidentifies Class 3 (letter D) and Class 7 (letter H).")