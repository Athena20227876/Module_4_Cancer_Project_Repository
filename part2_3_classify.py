# part2_3_classify.py
# BME 2315 Fall 2026, Module 4, Parts 2 and 3: Build, validate, improve, and test classification models (example template)
# Example question: Can genes associated with "Resisting Cell Death" predict lung cancer type (LUAD vs. LUSC)?
# Modify this script based on your own project question (cancer type(s), hallmark, and outcome of interest)

#%% Import required packages
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay

#%% 1. Load data
expression = pd.read_csv("train_expression_log2TPM.csv", index_col=0)  # rows = samples, columns = genes
metadata = pd.read_csv("train_metadata.csv", index_col=0)              # rows = samples
hallmarks = pd.read_csv("hallmark_genes_core.csv")                     # one column per hallmark

#%% 2. Your settings
HALLMARK = "Resisting Cell Death"   # column name in hallmark_genes_core.csv
CANCERS = ["LUAD", "LUSC"]          # cancer types to keep (None keeps all cancers)
TARGET = "cancer_type"              # metadata column you want to predict
POSITIVE = "LUSC"                   # value of TARGET treated as the positive class (1)
NEGATIVE = "LUAD" # other/negative class (LUAD) is 0

#%% 3. Filter genes and samples, then define the outcome (y)
genes = hallmarks[HALLMARK].dropna()        # drop the NA values in hallmark column
X = expression[genes]                       # expression data for selected hallmark
if CANCERS is not None:
    X = X[metadata.loc[X.index, "cancer_type"].isin(CANCERS)] # filter samples to only the selected cancer types

labels = metadata.loc[X.index, TARGET]      # match metadata to expression using the sample ID
valid = labels.notna() & ~labels.astype(str).str.startswith("[")   # drop blank and [Not Available]-type values
X, labels = X[valid], labels[valid]
y = (labels == POSITIVE).astype(int)        # 1 = positive class, 0 = everything else

print(f"{X.shape[1]} genes, {X.shape[0]} samples")
print(f"1 = {POSITIVE}, 0 = {NEGATIVE}")
print(y.value_counts())                     # check how balanced your classes are

#%% 4. Split into training and validation sets 
# Trying an 80/20 split here by changing the test size to 0.2.
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)

#%% 5. Choose ONE model for your project - this code has examples for Logistic Regression, Decision Tree, and Random Forest. 
# Or you can try another classifier model!
# Each section trains the model and first tests it on the validation set (hold-out validation).
# You will improve your model in Section 7 after you see these first results.

#%% 5A. Logistic regression
# genes are z-scored inside the pipeline (the scaler is fit on the training data only)
model_lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model_lr.fit(X_train, y_train)              # fit the model to the training data 
pred_lr = model_lr.predict(X_val)           # predicted classes for the validation set

# precision, recall, and F1 are calculated for the positive class
scores_lr = pd.Series({
    "Training accuracy": model_lr.score(X_train, y_train),
    "Validation accuracy": model_lr.score(X_val, y_val),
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

#%% 5B. Decision tree
# grows until every leaf is pure unless you set max_depth (try max_depth= a value between 3 to 5)
model_tree = DecisionTreeClassifier(random_state=0)
model_tree.fit(X_train, y_train)            # fit the model to the training data
pred_tree = model_tree.predict(X_val)       # predicted classes for the validation set

scores_tree = pd.Series({
    "Training accuracy": model_tree.score(X_train, y_train),
    "Validation accuracy": model_tree.score(X_val, y_val),
    "Precision": precision_score(y_val, pred_tree, zero_division=0),
    "Recall": recall_score(y_val, pred_tree, zero_division=0),
    "F1": f1_score(y_val, pred_tree, zero_division=0),
})
print(scores_tree.round(2).to_string())

scores_tree.plot.bar(rot=45)
plt.ylim(0, 1.05)
plt.ylabel("Score")
plt.title("Decision tree: training and validation scores\n(validation = hold-out, single 80/20 split)")
plt.tight_layout()
plt.show()

#%% 5C. Random forest
# many decision trees voting together
model_rf = RandomForestClassifier(n_estimators=100, random_state=0)
model_rf.fit(X_train, y_train)              # fit the model to the training data
pred_rf = model_rf.predict(X_val)           # predicted classes for the validation set

scores_rf = pd.Series({
    "Training accuracy": model_rf.score(X_train, y_train),
    "Validation accuracy": model_rf.score(X_val, y_val),
    "Precision": precision_score(y_val, pred_rf, zero_division=0),
    "Recall": recall_score(y_val, pred_rf, zero_division=0),
    "F1": f1_score(y_val, pred_rf, zero_division=0),
})
print(scores_rf.round(2).to_string())

scores_rf.plot.bar(rot=45)
plt.ylim(0, 1.05)
plt.ylabel("Score")
plt.title("Random forest: training and validation scores\n(validation = hold-out, single 80/20 split)")
plt.tight_layout()
plt.show()

#%% 6. Optional: compare models 
comparison = pd.DataFrame({"Logistic regression": scores_lr, "Decision tree": scores_tree, "Random forest": scores_rf})
print(comparison.round(2).to_string())

#%% 7. Improve your model
# So far you trained one model with its default settings and validated it with a single hold-out split.
# Now you will (A) check how stable that validation result is with 5-fold cross-validation, and
# (B) try a small menu of settings (hyperparameters) for your model and keep the best one.
# Everything in this section uses the TRAINING data only. The test set is still untouched.

#%% 7A. Trying K-fold cross-validation
# You may wish to try k-fold cross-validation instead of hold-out to boost your model's accuracy.
# The training data is split into k parts; each part takes a turn as the validation fold while the model trains on the other.
model = model_lr    # Logistic regression model selected. Change to model_tree or model_rf to match the section (5A, 5B, or 5C) you kept
k = 5 # 5-fold cross-validation
cv_acc = cross_val_score(model, X_train, y_train, cv=k, scoring="accuracy")     # one accuracy per fold 
holdout_acc = model.score(X_val, y_val)

print(f"Hold-out validation accuracy (1 split):  {holdout_acc:.2f}")
print(f"{k}-fold CV accuracy (mean +/- SD):        {cv_acc.mean():.2f} +/- {cv_acc.std():.2f}")
print(f"  accuracy of each fold:                 {cv_acc.round(2)}")

plt.bar(["Hold-out\n(1 split)", f"{k}-fold CV\n(mean of folds)"], [holdout_acc, cv_acc.mean()],
        yerr=[0, cv_acc.std()], capsize=6, color=["tab:orange", "tab:blue"])
plt.scatter([1] * k, cv_acc, color="black", zorder=3, label="Individual folds")
plt.ylim(0, 1.05)
plt.ylabel("Validation accuracy")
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
    print(f"Best setting: {search.best_params_}   ({k}-fold CV accuracy = {search.best_score_:.2f})")
    results.plot.barh(x="setting", y="mean_test_score", xerr="std_test_score", legend=False)
    plt.xlim(0, 1.05)
    plt.xlabel(f"{k}-fold CV accuracy")
    plt.ylabel("Setting")
    plt.title(title)
    plt.tight_layout()
    plt.show()

#%% 7B-1. Logistic regression
# C = how weakly the model is regularized: small C = strong regularization (smaller coefficients, simpler model)
menu_lr = {"logisticregression__C": [0.001, 0.01, 0.1, 1, 10]}
# Other settings you could add (inside the pipeline, names start with "logisticregression__"):
#   "logisticregression__penalty": ["l1", "l2"]   (L1 can set some gene coefficients to exactly 0; for "l1" also set solver="liblinear" in model_lr)
#   "logisticregression__class_weight": [None, "balanced"]
search_lr = GridSearchCV(model_lr, menu_lr, cv=k, scoring="accuracy")
search_lr.fit(X_train, y_train)
show_search(search_lr, "Logistic regression: tuning C")

final_lr = search_lr.best_estimator_        # best setting, refit on all of the training data
print(f"Validation accuracy before tuning: {model_lr.score(X_val, y_val):.2f}")
print(f"Validation accuracy after tuning:  {final_lr.score(X_val, y_val):.2f}")

#%% 7B-2. Decision tree
# max_depth = how many questions deep the tree can go (None = grow until every leaf is pure)
# min_samples_leaf = the fewest training samples allowed in a leaf (bigger = simpler tree)
menu_tree = {"max_depth": [2, 3, 5, 10, None], "min_samples_leaf": [1, 5, 20]}
# Other settings you could add:
#   "min_samples_split": [2, 10, 40]      (fewest samples a node needs before it can be split)
#   "max_features": [None, "sqrt", 0.3]   (how many genes each split is allowed to consider)
#   "ccp_alpha": [0, 0.001, 0.01]         (prunes the tree back: larger = smaller tree)
#   "criterion": ["gini", "entropy"]      (how the best split is scored)
search_tree = GridSearchCV(model_tree, menu_tree, cv=k, scoring="accuracy")
search_tree.fit(X_train, y_train)
show_search(search_tree, "Decision tree: tuning max_depth and min_samples_leaf")

final_tree = search_tree.best_estimator_    # best setting, refit on all of the training data
print(f"Validation accuracy before tuning: {model_tree.score(X_val, y_val):.2f}")
print(f"Validation accuracy after tuning:  {final_tree.score(X_val, y_val):.2f}")

#%% 7B-3. Random forest
# n_estimators = how many trees vote together
# max_depth = how deep each tree can grow (None = no limit)
menu_rf = {"n_estimators": [50, 100, 200], "max_depth": [3, 5, 10, None]}
# Other settings you could add:
#   "max_features": ["sqrt", "log2", 0.3]  (how many genes each split is allowed to consider; fewer = more varied trees)
#   "min_samples_leaf": [1, 5, 20]         (fewest training samples allowed in a leaf)
#   "min_samples_split": [2, 10, 40]
#   "max_samples": [0.5, 0.8, None]        (fraction of the training samples each tree sees; needs bootstrap=True, the default)
# Note: every setting you add multiplies the number of models to train, so a big menu can take a long time.
search_rf = GridSearchCV(model_rf, menu_rf, cv=k, scoring="accuracy")
search_rf.fit(X_train, y_train)
show_search(search_rf, "Random forest: tuning n_estimators and max_depth")

final_rf = search_rf.best_estimator_        # best setting, refit on all of the training data
print(f"Validation accuracy before tuning: {model_rf.score(X_val, y_val):.2f}")
print(f"Validation accuracy after tuning:  {final_rf.score(X_val, y_val):.2f}")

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
if CANCERS is not None:
    X_test = X_test[test_metadata.loc[X_test.index, "cancer_type"].isin(CANCERS)] # filter samples to only the selected cancer types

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
