import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix

# =====================================================
# 1. CARGA DEL DATASET
# =====================================================
url = "https://raw.githubusercontent.com/aperezn298/CienciaDatosSENA/main/04Datasets/dataset_ironia_sarcasmo.xlsx"
df = pd.read_excel(url)

print("\n=== VISTA GENERAL DEL DATASET ===\n")
print(df.head())
print("\nDimensiones:", df.shape)
print("\nInformación general:")
print(df.info())

# =====================================================
# 2. VARIABLES
# =====================================================
X = df["texto"]
y = df["es_ironico"]

print("\nDistribución de la variable objetivo:\n")
print(y.value_counts())

# =====================================================
# 3. TRAIN / TEST SPLIT
# =====================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# =====================================================
# 4. PIPELINE TF-IDF + REGRESIÓN LOGÍSTICA
# =====================================================
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1,2),
        max_features=5000
    )),
    ("clf", LogisticRegression(max_iter=1000))
])

print("\nEntrenando modelo...")
pipeline.fit(X_train, y_train)
print("Modelo entrenado correctamente.")

# =====================================================
# 5. EVALUACIÓN
# =====================================================
y_pred = pipeline.predict(X_test)

print("\n=== REPORTE DE CLASIFICACIÓN ===\n")
print(classification_report(y_test, y_pred))

print("\nMATRIZ DE CONFUSIÓN:")
print(confusion_matrix(y_test, y_pred))
