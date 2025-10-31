
#%%
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import GridSearchCV
#%%
# Load the dataset
df = pd.read_csv("D:/zoology download/Projects-20240722T093004Z-001/Projects/forest_cover_prediction/forest_cover_prediction/train.csv")
print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())
#%%
#check for missing values
print("Missing values per column:\n", df.isnull().sum())
#%%
df = df.drop(columns=['Id']) # drop ID as it is not a feature
X = df.drop(columns=['Cover_Type'])
y = df['Cover_Type']
# %%
# Identify continuous (numeric) features vs. binary categorical features
binary_cols = [col for col in X.columns if 'Wilderness_Area' in col or 'Soil_Type' in col]
numeric_cols = [col for col in X.columns if col not in binary_cols]
#%%
print(binary_cols)
print(numeric_cols)
# %%
 # Scale numeric features
scaler = StandardScaler()
X[numeric_cols] = scaler.fit_transform(X[numeric_cols])

# %%
plt.figure(figsize=(6,4))
sns.countplot(x=y)
plt.title("Distribution of Cover_Type classes")
plt.xlabel("Cover Type")
plt.ylabel("Count")
plt.show()
# %%
# Compute correlation matrix for numeric features
corr = df[numeric_cols + ['Cover_Type']].corr()
plt.figure(figsize=(10,8))
sns.heatmap(corr, cmap='coolwarm', center=0, annot=False)
plt.title("Correlation Matrix of Features")
plt.show()
# %%
#Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
#%%
#hyperparameter tuning
param_grid = {
 'n_estimators': [50, 100, 200],
 'max_depth': [None, 10, 20]
}
rf = RandomForestClassifier(random_state=42)
grid_search = GridSearchCV(rf, param_grid, cv=3, scoring='accuracy')
grid_search.fit(X_train, y_train)
print("Best RF params:", grid_search.best_params_)
print("Best RF CV accuracy:", grid_search.best_score_)
#%%
models = {
 'Logistic_Regression': LogisticRegression( max_iter=1000, multi_class='multinomial', solver='saga'),
 'SVM_(RBF)': SVC( kernel='rbf', C=1.0, probability=False),
 'Random_Forest': RandomForestClassifier(**grid_search.best_params_, class_weight='balanced', random_state=42),
 'Gradient_Boosting': GradientBoostingClassifier(**grid_search.best_params_, learning_rate=0.1, random_state=42)
 }
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    print(f"\n{name} Accuracy: {model.score(X_test, y_test):.4f}")
    from sklearn.metrics import classification_report, confusion_matrix
    print(classification_report(y_test, preds, zero_division=0))
for name, model in models.items():
    preds = model.predict(X_test)
    cm = confusion_matrix(y_test, preds)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f"{name} Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.show()
# %%
#model comparison
model_names = list(models.keys()) 
accuracies = [models[name].score(X_test, y_test) for name in models] 
plt.figure(figsize=(6,4))
sns.barplot(x=model_names, y=accuracies, palette='pastel')
plt.ylim(0,1)
plt.ylabel("Test Accuracy")
plt.xticks(rotation=45)
plt.title("Model Accuracy Comparison")
plt.show()

# %%
#create pickle files for all
import pickle
# Iterate over the dictionary using .items() to get both the model name (key) and the model object (value)
for name, model_obj in models.items():
    # Construct a unique filename for each model using an f-string
    filename = f"{name}.pkl"
    try:
        with open(filename, 'wb') as file:
            pickle.dump(model_obj, file) # Dump the actual model object, not the name
        print(f"Successfully pickled model '{name}' to {filename}")
    except Exception as e:
        print(f"Error pickling model '{name}': {e}")

#%%