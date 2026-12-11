# part2_3_classify.py
# BME 2315 Fall 2026, Module 4, Parts 2 and 3: Build, validate, improve, and test classification models (example template)
# Example question: Can genes associated with "Resisting Cell Death" predict lung cancer type (LUAD vs. LUSC)?
# Modify this script based on your own project question (cancer type(s), hallmark, and outcome of interest)

#%% Import required packages
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_validate, train_test_split, cross_val_score, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, balanced_accuracy_score
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay

#%% 1. Load data
expression = pd.read_csv("train_expression_log2TPM.csv", index_col=0)  # rows = samples, columns = genes
metadata = pd.read_csv("train_metadata.csv", index_col=0)              # rows = samples
hallmarks = pd.read_csv("hallmark_genes_core.csv")                     # one column per hallmark

#%% 2. Your settings
HALLMARK = "Tissue Invasion and Metastasis"   # column name in hallmark_genes_core.csv
CANCER = ["KIRC"]          # cancer types to keep (None keeps all cancers)
TARGET = "OS_3yr"              # metadata column you want to predict
POSITIVE = "Died <=3 yr"                   # value of TARGET treated as the positive class (1)
NEGATIVE = "Alive at 3 yr" # other/negative class (LUAD) is 0

#%% 3. Filter genes and samples, then define the outcome (y)
genes = hallmarks[HALLMARK].dropna()        # drop the NA values in hallmark column
genes = genes[genes.isin(expression.columns)] # keep only genes in expression data
X = expression[genes]                       # expression data for selected hallmark
if CANCER is not None:
    X = X[metadata.loc[X.index, "cancer_type"].isin(CANCER)] # filter samples to only the selected cancer types

t = 3 * 365.25
died = (metadata["OS"] == 1) & (metadata["OS.time"] <= t)
alive = metadata["OS.time"] > t
metadata["OS_3yr"] = np.select([died, alive], ["Died <=3 yr", "Alive at 3 yr"], default="Excluded")

labels = metadata.loc[X.index, TARGET]
print("\nActual outcome labels:")
print(labels.value_counts(dropna=False))

# Keep only samples with one of the two intended outcome labels
valid = labels.isin([POSITIVE, NEGATIVE])

X = X.loc[valid]
labels = labels.loc[valid]

# 1 = died within 3 years; 0 = alive at 3 years
y = (labels == POSITIVE).astype(int)

# Check that both classes are present
print("\nClass counts:")
print(y.value_counts())

if y.nunique() < 2:
    raise ValueError("Only one outcome class remains. Check POSITIVE and NEGATIVE labels.")

print(f"{X.shape[1]} genes, {X.shape[0]} samples")
print(f"1 = {POSITIVE}, 0 = {NEGATIVE}")
print(y.value_counts())                     # check how balanced your classes are

#%% 4. Split into training and validation sets 
# Trying an 80/20 split here by changing the test size to 0.2.
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)

#%% 5A. Logistic Regression Model
# grows until every leaf is pure unless you set max_depth (try max_depth= a value between 3 to 5)
# genes are z-scored inside the pipeline (the scaler is fit on the training data only)
# class_weight="balanced" because the classes are uneven (about 29% died vs. 71% alive)

model_lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
model_lr.fit(X_train, y_train)              # fit the model to the training data 
pred_lr = model_lr.predict(X_val)           # predicted classes for the validation set

# precision, recall, and F1 are calculated for the positive class
scores_lr = pd.Series({
    "Training accuracy": model_lr.score(X_train, y_train),
    "Validation accuracy": model_lr.score(X_val, y_val),
    "Balanced accuracy": balanced_accuracy_score(y_val, pred_lr),
    "Precision": precision_score(y_val, pred_lr, zero_division=0),
    "Recall": recall_score(y_val, pred_lr, zero_division=0),
    "F1": f1_score(y_val, pred_lr, zero_division=0),
})
print(scores_lr.round(2).to_string())

scores_lr.plot.bar(rot=45)
plt.ylim(0, 1.05)
plt.ylabel("Score")
plt.title("Logistic regression: training and validation scores\n(validation = hold-out, single 80/20 split)")
plt.tight_layout()
plt.show()

#%% 5B. Decision Tree Model
# DEcision tree model: grows until every leaf is pure unless you set max_depth. Genes don't have to be z-scored
model_tree = DecisionTreeClassifier(random_state=0, class_weight="balanced")
model_tree.fit(X_train, y_train)            # fit the model to the training data
pred_tree = model_tree.predict(X_val)       # predicted classes for the validation set

scores_tree = pd.Series({
    "Training accuracy": model_tree.score(X_train, y_train),
    "Validation accuracy": model_tree.score(X_val, y_val),
    "Balanced accuracy": balanced_accuracy_score(y_val, pred_tree),
    "Precision": precision_score(y_val, pred_tree, zero_division=0),
    "Recall": recall_score(y_val, pred_tree, zero_division=0),
    "F1": f1_score(y_val, pred_tree, zero_division=0),
})
print(f"Default decision tree (depth {model_tree.get_depth()}, {model_tree.get_n_leaves()} leaves):")
print(scores_tree.round(2).to_string())

# Choose max_depth with 5-fold cross-validation on the training data. Shallower trees unable to memoraize ever patient, which reduces overfitting.
depths = range(1, 11)
cv_train, cv_val = [], []
for d in depths:
    res = cross_validate(DecisionTreeClassifier(max_depth=d, class_weight="balanced", random_state=0),
                         X_train, y_train, cv=5, scoring="balanced_accuracy", return_train_score=True)
    cv_train.append(res["train_score"].mean())
    cv_val.append(res["test_score"].mean())

plt.plot(depths, cv_train, "o-", color="blue", label="Training folds")
plt.plot(depths, cv_val, "o-", color="orange", label="Validation folds")
plt.axhline(0.5, color="gray", linestyle="--", label="Chance")
plt.xlabel("max_depth")
plt.ylabel("Balanced accuracy (5-fold CV mean)")
plt.title("Decision tree: effect of tree depth")
plt.legend()
plt.tight_layout()
plt.show()

best_depth = list(depths)[int(np.argmax(cv_val))]
print("CV balanced accuracy by max_depth:", {d: round(float(v), 2) for d, v in zip(depths, cv_val)})
print(f"Chosen max_depth: {best_depth}")

model_tree_final = DecisionTreeClassifier(max_depth=best_depth, min_samples_leaf=5, class_weight="balanced", random_state=0)
model_tree_final.fit(X_train, y_train)
pred_tree_final = model_tree_final.predict(X_val)

# Final tree with chosen depth, min_samples_leaf=5 stops leaves built around 1-2 patients
scores_tree_final = pd.Series({
    "Training accuracy": model_tree_final.score(X_train, y_train),
    "Validation accuracy": model_tree_final.score(X_val, y_val),
    "Balanced accuracy": balanced_accuracy_score(y_val, pred_tree_final),
    "Precision": precision_score(y_val, pred_tree_final, zero_division=0),
    "Recall": recall_score(y_val, pred_tree_final, zero_division=0),
    "F1": f1_score(y_val, pred_tree_final, zero_division=0),
})
print(f"\nDepth-limited decision tree (max_depth={best_depth}):")
print(scores_tree_final.round(2).to_string())

pd.DataFrame({"Default tree": scores_tree, f"max_depth={best_depth} tree": scores_tree_final}).plot.bar(rot=45, color=["steelblue", "orange"])
plt.ylim(0, 1.05)
plt.ylabel("Score")
plt.title("Decision tree: default vs. depth-limited\n(validation = hold-out, single 80/20 split)")
plt.tight_layout()
plt.show()

#%% 6. Optional: compare models 
comparison = pd.DataFrame({"Logistic regression": scores_lr, "Decision tree (default)": scores_tree,
                           f"Decision tree (max_depth={best_depth})": scores_tree_final})
print(comparison.round(2).to_string())

#%% 7. Improve your model
# Only ~120 patients, 80/20 split leaves 24 patients for validation, noisy results.

#%% 7A. Trying K-fold cross-validation
# Training data split into K parts and each part takes a turn on validation while model trains other parts

model = model_lr    # Logistic regression model
k = 5 # 5-fold cross-validation
cv_acc = cross_val_score(model, X_train, y_train, cv=k, scoring="balanced_accuracy")     # one balanced accuracy per fold
holdout_acc = balanced_accuracy_score(y_val, model.predict(X_val))

print(f"Hold-out validation balanced accuracy (1 split):  {holdout_acc:.2f}")
print(f"{k}-fold CV balanced accuracy (mean +/- SD):        {cv_acc.mean():.2f} +/- {cv_acc.std():.2f}")
print(f"  balanced accuracy of each fold:                 {cv_acc.round(2)}")

plt.bar(["Hold-out\n(1 split)", f"{k}-fold CV\n(mean of folds)"], [holdout_acc, cv_acc.mean()],
        yerr=[0, cv_acc.std()], capsize=6, color=["tab:orange", "tab:blue"])
plt.scatter([1] * k, cv_acc, color="black", zorder=3, label="Individual folds")
plt.ylim(0, 1.05)
plt.ylabel("Validation balanced accuracy")
plt.title(f"Hold-out vs. {k}-fold cross-validation")
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()

model = model_tree_final    # Decision tree (depth-limited, Section 5B) selected. Change to model_lr or model_rf to use another model
k = 5 # 5-fold cross-validation
metrics = {"Accuracy": "accuracy", "Balanced accuracy": "balanced_accuracy",
           "Precision": "precision", "Recall": "recall", "F1": "f1"}
cv_results = cross_validate(model, X_train, y_train, cv=k, scoring=metrics)   # one score per fold for each metric
cv_table = pd.DataFrame({name: cv_results[f"test_{name}"] for name in metrics},
                        index=[f"Fold {i+1}" for i in range(k)])
cv_table.loc["Mean"] = cv_table.mean()
cv_table.loc["SD"] = cv_table.iloc[:k].std()
print(cv_table.round(2).to_string())

cv_acc = cv_table.loc[[f"Fold {i+1}" for i in range(k)], "Balanced accuracy"]   # per-fold balanced accuracy for the plot
holdout_acc = balanced_accuracy_score(y_val, model.predict(X_val))
print(f"\nHold-out validation balanced accuracy (1 split):  {holdout_acc:.2f}")
print(f"{k}-fold CV balanced accuracy (mean +/- SD):        {cv_acc.mean():.2f} +/- {cv_acc.std():.2f}")

plt.bar(["Hold-out\n(1 split)", f"{k}-fold CV\n(mean of folds)"], [holdout_acc, cv_acc.mean()],
        yerr=[0, cv_acc.std()], capsize=6, color=["tab:orange", "tab:blue"])
plt.scatter([1] * k, cv_acc, color="black", zorder=3, label="Individual folds")
plt.ylim(0, 1.05)
plt.ylabel("Validation balanced accuracy")
plt.title(f"Hold-out vs. {k}-fold cross-validation")
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()

#%% 7B. Tune your model's settings (hyperparameters)
# Each model below has a small menu of settings. GridSearchCV tries every combination in the menu,
# scores each with k-fold cross-validation on the training data, and refits the best one on all the training data.
# The menus are only a starting point: edit the lists, or add any other setting of your model as a new key (see the ideas under each menu).
# The scikit-learn documentation lists every setting for each model

def show_search(search, title):
    """Print and plot the cross-validation accuracy of every setting that was tried."""
    results = pd.DataFrame(search.cv_results_)
    results["setting"] = results["params"].apply(lambda d: ", ".join(f"{k.split('__')[-1]}={v}" for k, v in d.items()))
    print(results[["setting", "mean_test_score", "std_test_score"]].round(3).to_string(index=False))
    print(f"Best setting: {search.best_params_}   ({k}-fold CV balanced accuracy = {search.best_score_:.2f})")
    results.plot.barh(x="setting", y="mean_test_score", xerr="std_test_score", legend=False)
    plt.xlim(0, 1.05)
    plt.xlabel(f"{k}-fold CV balanced accuracy")
    plt.ylabel("Setting")
    plt.title(title)
    plt.tight_layout()
    plt.show()

#%% 7C. Logistic regression
# C = how weakly the model is regularized: small C = strong regularization (smaller coefficients, simpler model)
menu_lr = {"logisticregression__C": [0.001, 0.01, 0.1, 1, 10]}
# Other settings you could add (inside the pipeline, names start with "logisticregression__"):
#   "logisticregression__penalty": ["l1", "l2"]   (L1 can set some gene coefficients to exactly 0; for "l1" also set solver="liblinear" in model_lr)
#   "logisticregression__class_weight": [None, "balanced"]
search_lr = GridSearchCV(model_lr, menu_lr, cv=k, scoring="balanced_accuracy")
search_lr.fit(X_train, y_train)
show_search(search_lr, "Logistic regression: tuning C")

final_lr = search_lr.best_estimator_        # best setting, refit on all of the training data
print(f"Validation balanced accuracy before tuning: {balanced_accuracy_score(y_val, model_lr.predict(X_val)):.2f}")
print(f"Validation balanced accuracy after tuning:  {balanced_accuracy_score(y_val, final_lr.predict(X_val)):.2f}")

# ======================================================================================================
# PART 3: TEST SET EVALUATION 
# Do NOT run anything below this line until you have finished Section 7 and chosen your final model.
# Run Part 3 only once: the test set gives an honest estimate only if it does not influence any choice you make.
# If you change your model after seeing test results, your test results are no longer a fair estimate.
# ======================================================================================================

#%% 8. Load the test data and prepare it exactly like the training data
test_expression = pd.read_csv("test_expression_log2TPM.csv", index_col=0)
test_metadata = pd.read_csv("test_metadata.csv", index_col=0)

X_test = test_expression[genes]             # same genes as the training data
if CANCER is not None:
    X_test = X_test[test_metadata.loc[X_test.index, "cancer_type"].isin(CANCER)] # filter samples to only the selected cancer types

test_labels = test_metadata.loc[X_test.index, TARGET]
valid = test_labels.notna() & ~test_labels.astype(str).str.startswith("[")
X_test, test_labels = X_test[valid], test_labels[valid]
y_test = (test_labels == POSITIVE).astype(int)      # same positive class as before
others = sorted(set(labels) - {POSITIVE})          # the label(s) that make up class 0
class_names = [others[0] if len(others) == 1 else f"not {POSITIVE}", POSITIVE]   # names for class 0 and class 1

print(f"{X_test.shape[0]} test samples")
print(y_test.value_counts())

#%% 8A. Logistic regression: test set results
pred_lr = final_lr.predict(X_test)
test_scores_lr = pd.Series({
    "Test accuracy": final_lr.score(X_test, y_test),
    "Precision": precision_score(y_test, pred_lr, zero_division=0),
    "Recall": recall_score(y_test, pred_lr, zero_division=0),
    "F1": f1_score(y_test, pred_lr, zero_division=0),
})
print(test_scores_lr.round(2).to_string())

ConfusionMatrixDisplay.from_estimator(final_lr, X_test, y_test, display_labels=class_names, cmap="Blues")
plt.title("Logistic regression: confusion matrix (test set)")
plt.tight_layout()
plt.show()

RocCurveDisplay.from_estimator(final_lr, X_test, y_test, name="Logistic regression")
plt.plot([0, 1], [0, 1], "k--", label="Chance (AUC = 0.5)")   # dashed line: a model guessing at random
plt.legend(loc="lower right")
plt.xlabel(f"False positive rate (positive class = {POSITIVE})")
plt.ylabel(f"True positive rate (positive class = {POSITIVE})")
plt.title("Logistic regression: ROC curve (test set)")
plt.tight_layout()
plt.show()

PrecisionRecallDisplay.from_estimator(final_lr, X_test, y_test, name="Logistic regression")
plt.xlabel(f"Recall (positive class = {POSITIVE})")
plt.ylabel(f"Precision (positive class = {POSITIVE})")
plt.title("Logistic regression: precision-recall curve (test set)")
plt.tight_layout()
plt.show()

# Coefficients: 5 most negative and 5 most positive genes 
coefficients = pd.Series(final_lr[-1].coef_[0], index=X.columns).sort_values()
pd.concat([coefficients.head(5), coefficients.tail(5)]).plot.barh()
plt.xlabel(f"Coefficient (positive = predicts {POSITIVE})")
plt.ylabel("Gene")
plt.title("Logistic regression: genes with the largest coefficients")
plt.tight_layout()
plt.show()

#%% 8B. Decision tree: test set results
pred_tree = final_tree.predict(X_test)
test_scores_tree = pd.Series({
    "Test accuracy": final_tree.score(X_test, y_test),
    "Precision": precision_score(y_test, pred_tree, zero_division=0),
    "Recall": recall_score(y_test, pred_tree, zero_division=0),
    "F1": f1_score(y_test, pred_tree, zero_division=0),
})
print(test_scores_tree.round(2).to_string())

ConfusionMatrixDisplay.from_estimator(final_tree, X_test, y_test, display_labels=class_names, cmap="Blues")
plt.title("Decision tree: confusion matrix (test set)")
plt.tight_layout()
plt.show()

RocCurveDisplay.from_estimator(final_tree, X_test, y_test, name="Decision tree")
plt.plot([0, 1], [0, 1], "k--", label="Chance (AUC = 0.5)")   # dashed line: a model guessing at random
plt.legend(loc="lower right")
plt.xlabel(f"False positive rate (positive class = {POSITIVE})")
plt.ylabel(f"True positive rate (positive class = {POSITIVE})")
plt.title("Decision tree: ROC curve (test set)")
plt.tight_layout()
plt.show()

PrecisionRecallDisplay.from_estimator(final_tree, X_test, y_test, name="Decision tree")
plt.xlabel(f"Recall (positive class = {POSITIVE})")
plt.ylabel(f"Precision (positive class = {POSITIVE})")
plt.title("Decision tree: precision-recall curve (test set)")
plt.tight_layout()
plt.show()

# Tree diagram: only the top 3 levels are drawn (the full tree is too large to read)
plt.figure(figsize=(16, 8))
plot_tree(final_tree, max_depth=3, feature_names=list(X.columns), class_names=class_names, filled=True, fontsize=8)
plt.title("Decision tree: top 3 levels")
plt.show()

# Feature importance: top 10 genes
tree_importances = pd.Series(final_tree.feature_importances_, index=X.columns).nlargest(10)
tree_importances.sort_values().plot.barh()
plt.xlabel("Feature importance")
plt.ylabel("Gene")
plt.title("Decision tree: top 10 most important genes")
plt.tight_layout()
plt.show()

#%% 8C. Random forest: test set results
pred_rf = final_rf.predict(X_test)
test_scores_rf = pd.Series({
    "Test accuracy": final_rf.score(X_test, y_test),
    "Precision": precision_score(y_test, pred_rf, zero_division=0),
    "Recall": recall_score(y_test, pred_rf, zero_division=0),
    "F1": f1_score(y_test, pred_rf, zero_division=0),
})
print(test_scores_rf.round(2).to_string())

ConfusionMatrixDisplay.from_estimator(final_rf, X_test, y_test, display_labels=class_names, cmap="Blues")
plt.title("Random forest: confusion matrix (test set)")
plt.tight_layout()
plt.show()

RocCurveDisplay.from_estimator(final_rf, X_test, y_test, name="Random forest")
plt.plot([0, 1], [0, 1], "k--", label="Chance (AUC = 0.5)")   # dashed line: a model guessing at random
plt.legend(loc="lower right")
plt.xlabel(f"False positive rate (positive class = {POSITIVE})")
plt.ylabel(f"True positive rate (positive class = {POSITIVE})")
plt.title("Random forest: ROC curve (test set)")
plt.tight_layout()
plt.show()

PrecisionRecallDisplay.from_estimator(final_rf, X_test, y_test, name="Random forest")
plt.xlabel(f"Recall (positive class = {POSITIVE})")
plt.ylabel(f"Precision (positive class = {POSITIVE})")
plt.title("Random forest: precision-recall curve (test set)")
plt.tight_layout()
plt.show()

# Feature importance: top 10 genes
rf_importances = pd.Series(final_rf.feature_importances_, index=X.columns).nlargest(10)
rf_importances.sort_values().plot.barh()
plt.xlabel("Feature importance")
plt.ylabel("Gene")
plt.title("Random forest: top 10 most important genes")
plt.tight_layout()
plt.show()

#%% Future work idea: uneven classes (balanced accuracy and class weights)
# Our two classes (LUAD and LUSC) are about the same size, so accuracy is a fair summary.
# If you compare classes of very different sizes, accuracy can look good even when the model ignores the small class
# (for example, always predicting the big class). Two changes would help:
#
# 1) Tell the model to pay more attention to the small class when it trains:
#    model_lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
#    model_tree = DecisionTreeClassifier(random_state=0, class_weight="balanced")
#    model_rf = RandomForestClassifier(n_estimators=100, random_state=0, class_weight="balanced")
#
# 2) Report balanced accuracy, the average of the recall for each class, instead of (or next to) accuracy:
#    from sklearn.metrics import balanced_accuracy_score
#    print(balanced_accuracy_score(y_val, model_lr.predict(X_val)))
#    cross_val_score(model_lr, X_train, y_train, cv=5, scoring="balanced_accuracy")
