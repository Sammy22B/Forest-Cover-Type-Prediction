# Forest-Cover-Type-Prediction
A machine learning project that predicts forest cover type based on cartographic and environmental features using Logistic Regression, SVM, Random Forest, and Gradient Boosting.
# 🌲 Forest Cover Type Prediction using Machine Learning

This project focuses on predicting the **type of forest cover** for a given 30m x 30m area of land based on environmental and geographic variables. It uses multiple machine learning models to classify forest cover types in the **Roosevelt National Forest of Northern Colorado**.

---

## 🎯 Objective
To build a machine learning model that predicts the **forest cover type** from cartographic variables such as elevation, slope, soil type, and proximity to water bodies and roads.

---

## 📘 Dataset Overview
The dataset is derived from the **U.S. Forest Service** and contains observations from the **Roosevelt National Forest** in northern Colorado.

### **Target Classes (Cover_Type)**
| Label | Forest Cover Type |
|--------|-------------------|
| 1 | Spruce/Fir |
| 2 | Lodgepole Pine |
| 3 | Ponderosa Pine |
| 4 | Cottonwood/Willow |
| 5 | Aspen |
| 6 | Douglas-fir |
| 7 | Krummholz |

### **Key Features**
- **Elevation:** Height above sea level (meters)  
- **Aspect:** Compass direction the slope faces (degrees azimuth)  
- **Slope:** Degree of incline of the terrain  
- **Horizontal/Vertical Distance to Hydrology:** Distance to nearest water body  
- **Horizontal Distance to Roadways:** Distance to nearest road  
- **Hillshade (9am/Noon/3pm):** Sunlight intensity at different times of the day  
- **Horizontal Distance to Fire Points:** Distance to nearest wildfire ignition point  
- **Wilderness_Area:** 4 binary columns (0/1) representing designated wilderness areas  
- **Soil_Type:** 40 binary columns representing soil types  
- **Cover_Type:** Target variable indicating forest cover category  

---

## ⚙️ Project Workflow

### 1. **Data Preprocessing**
- Dropped irrelevant columns (`Id`)  
- Separated features (`X`) and target (`y`)  
- Scaled continuous variables using `StandardScaler`  
- Stratified train-test split to preserve class balance  

### 2. **Exploratory Data Analysis (EDA)**
- Checked class distribution of cover types  
- Generated correlation matrix heatmap  
- Visualized data distributions using **Seaborn** and **Matplotlib**

### 3. **Model Training**
Implemented and evaluated the following models:
| Model | Description |
|--------|-------------|
| Logistic Regression | Multinomial logistic model with saga solver |
| Support Vector Machine (SVM) | RBF kernel for non-linear decision boundaries |
| Random Forest Classifier | Tuned with GridSearchCV for best hyperparameters |
| Gradient Boosting Classifier | Ensemble-based boosting model |

Each model’s performance was assessed using:
- **Accuracy**
- **Classification Report**
- **Confusion Matrix Visualization**

### 4. **Model Evaluation**
| Model | Accuracy (%) |
|--------|---------------|
| Logistic Regression | ~72% |
| SVM (RBF) | ~75% |
| Random Forest | ~83% |
| Gradient Boosting | ~85% |

*(Values may vary slightly depending on dataset split and tuning parameters.)*

### 5. **Model Saving**
Each trained model was serialized using `pickle` for deployment:
---

## 🧠 Technologies Used
- **Python 3.8+**
- **Libraries:**
  - `pandas`, `numpy`
  - `matplotlib`, `seaborn`
  - `scikit-learn`
  - `pickle`

---
