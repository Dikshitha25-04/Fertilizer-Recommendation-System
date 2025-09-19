import pandas as pd
import numpy as np
import time
import matplotlib.pyplot as plt
import os
import joblib

from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, balanced_accuracy_score, confusion_matrix, ConfusionMatrixDisplay

from xgboost import XGBClassifier
from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.linear_model import LogisticRegression


from imblearn.over_sampling import SMOTE



data = pd.read_csv("f3.csv")


le_crop = LabelEncoder()
le_fert = LabelEncoder()
le_soil = LabelEncoder()


data['Crop Type'] = le_crop.fit_transform(data['Crop Type'])
data['Fertilizer Name'] = le_fert.fit_transform(data['Fertilizer Name'])
data['Soil Type'] = le_soil.fit_transform(data['Soil Type'])


X = data[['Crop Type', 'Nitrogen', 'Phosphorous', 'Potassium',
          'Soil Type', 'Temparature', 'Humidity', 'Moisture']]
y = data['Fertilizer Name']



kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

xgb_acc, xgb_bal = [], []
tabnet_acc, tabnet_bal = [], []
stack_acc, stack_bal = [], []

fold = 1
for train_index, test_index in kf.split(X, y):
    print(f"\n===== Fold {fold} =====")
    fold += 1

    # Split data
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]

    # Apply SMOTE only on training set
    
    smote = SMOTE(random_state=42)
    X_train, y_train = smote.fit_resample(X_train, y_train)

    # Scale for TabNet
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)




xgb_model = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss')

start_time = time.time()
xgb_model.fit(X_train, y_train)
train_time_xgb = time.time() - start_time

start_time = time.time()
y_pred_xgb = xgb_model.predict(X_test)
pred_time_xgb = time.time() - start_time

train_acc_xgb = accuracy_score(y_train, xgb_model.predict(X_train))
test_acc_xgb = accuracy_score(y_test, y_pred_xgb)
bal_acc_xgb = balanced_accuracy_score(y_test, y_pred_xgb)

print("\n=== XGBoost Results ===")
print("Training Accuracy:", train_acc_xgb)
print("Test Accuracy:", test_acc_xgb)
print("Balanced Accuracy:", bal_acc_xgb)
print("Training Time: %.4f sec" % train_time_xgb)
print("Prediction Time: %.6f sec" % pred_time_xgb)


X_train_np, y_train_np = X_train_scaled, y_train.to_numpy()
X_test_np, y_test_np = X_test_scaled, y_test.to_numpy()

tabnet_model = TabNetClassifier(verbose=0, seed=42)

start_time = time.time()
tabnet_model.fit(
    X_train_np, y_train_np,
    eval_set=[(X_test_np, y_test_np)],
    eval_metric=['accuracy'],
    max_epochs=50,
    patience=10,
    batch_size=256,
    virtual_batch_size=128
)
train_time_tabnet = time.time() - start_time

start_time = time.time()
y_pred_tabnet = tabnet_model.predict(X_test_np)
pred_time_tabnet = time.time() - start_time

train_acc_tabnet = accuracy_score(y_train_np, tabnet_model.predict(X_train_np))
test_acc_tabnet = accuracy_score(y_test_np, y_pred_tabnet)
bal_acc_tabnet = balanced_accuracy_score(y_test_np, y_pred_tabnet)

print("\n=== TabNet Results ===")
print("Training Accuracy:", train_acc_tabnet)
print("Test Accuracy:", test_acc_tabnet)
print("Balanced Accuracy:", bal_acc_tabnet)
print("Training Time: %.4f sec" % train_time_tabnet)
print("Prediction Time: %.6f sec" % pred_time_tabnet)



train_proba_xgb = xgb_model.predict_proba(X_train)
train_proba_tabnet = tabnet_model.predict_proba(X_train_scaled)

test_proba_xgb = xgb_model.predict_proba(X_test)
test_proba_tabnet = tabnet_model.predict_proba(X_test_scaled)

X_train_stack = np.hstack((train_proba_xgb, train_proba_tabnet))
X_test_stack = np.hstack((test_proba_xgb, test_proba_tabnet))

meta_model = LogisticRegression(max_iter=1000)

start_time = time.time()
meta_model.fit(X_train_stack, y_train)
train_time_stack = time.time() - start_time

start_time = time.time()
y_pred_stack = meta_model.predict(X_test_stack)
pred_time_stack = time.time() - start_time

train_acc_stack = accuracy_score(y_train, meta_model.predict(X_train_stack))
test_acc_stack = accuracy_score(y_test, y_pred_stack)
bal_acc_stack = balanced_accuracy_score(y_test, y_pred_stack)

print("\n=== Stacking Model (XGBoost + TabNet → Logistic Regression) ===")
print("Training Accuracy:", train_acc_stack)
print("Test Accuracy:", test_acc_stack)
print("Balanced Accuracy:", bal_acc_stack)
print("Training Time: %.4f sec" % train_time_stack)
print("Prediction Time: %.6f sec" % pred_time_stack)
print("\nClassification Report (Stacking):\n", classification_report(y_test, y_pred_stack))



metrics = {
    "XGBoost": [train_acc_xgb, test_acc_xgb, bal_acc_xgb, train_time_xgb, pred_time_xgb],
    "TabNet": [train_acc_tabnet, test_acc_tabnet, bal_acc_tabnet, train_time_tabnet, pred_time_tabnet],
    "Stacking": [train_acc_stack, test_acc_stack, bal_acc_stack, train_time_stack, pred_time_stack]
}

metrics_df = pd.DataFrame(metrics, index=[
    "Training Accuracy", "Test Accuracy", "Balanced Accuracy",
    "Training Time (s)", "Prediction Time (s)"
])



print("\n=== Final Comparison Table (with Stacking) ===")
print(metrics_df)

metrics_df.T[["Training Accuracy", "Test Accuracy", "Balanced Accuracy"]].plot(kind="bar")
plt.title("Accuracy Comparison: XGBoost vs TabNet vs Stacking")
plt.ylabel("Score")
plt.show()



cm_xgb = confusion_matrix(y_test, y_pred_xgb)
cm_tabnet = confusion_matrix(y_test_np, y_pred_tabnet)
cm_stack = confusion_matrix(y_test, y_pred_stack)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("Confusion Matrices: XGBoost, TabNet, Stacking", fontsize=16)

ConfusionMatrixDisplay(cm_xgb).plot(ax=axes[0], colorbar=False)
axes[0].set_title("XGBoost")

ConfusionMatrixDisplay(cm_tabnet).plot(ax=axes[1], colorbar=False)
axes[1].set_title("TabNet")

ConfusionMatrixDisplay(cm_stack).plot(ax=axes[2], colorbar=False)
axes[2].set_title("Stacking")

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()



print("\n=== Classification Report: XGBoost ===")
print(classification_report(y_test, y_pred_xgb))

print("\n=== Classification Report: TabNet ===")
print(classification_report(y_test_np, y_pred_tabnet))

print("\n=== Classification Report: Stacking ===")
print(classification_report(y_test, y_pred_stack))
