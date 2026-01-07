import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.decomposition import PCA
from sklearn.model_selection import cross_val_predict
from imblearn.over_sampling import SMOTE
import seaborn as sns
import os
import zipfile
import warnings

#warnings.filterwarnings("ignore")

# ------------------------------
# VERİ SETİNİ YÜKLE
# ------------------------------
zip_file_path = "parkinsons.zip"
data_file_name = "parkinsons.data"

# ZIP dosyasını aç ve veri dosyasını çıkar
with zipfile.ZipFile(zip_file_path, 'r') as zip_ref:
    zip_ref.extract(data_file_name)

# Veri setini yükle
data = pd.read_csv(data_file_name)

# Veri setine genel bakış
print("Veri seti boyutları:", data.shape)
print(data.head())

print("Veri setindeki toplam insan sayısı:", len(data))
# Veri setindeki kişi sayısını görselleştir
plt.figure(figsize=(6, 4))
sns.countplot(x='status', data=data, palette='Set2')
plt.title("Parkinson Hastalığı Durum Dağılımı")
plt.xlabel("Parkinson Durumu (0: Sağlıklı, 1: Parkinson)")
plt.ylabel("Kişi Sayısı")
plt.show()


# ------------------------------
# VERİ SETİ GÖRSELLEŞTİRMESİ
# ------------------------------
plt.figure(figsize=(6, 4))
sns.countplot(x='status', data=data, palette='Set2')
plt.title("Parkinson Hastalığı Durum Dağılımı")
plt.xlabel("Parkinson Durumu (0: Sağlıklı, 1: Parkinson)")
plt.ylabel("Sayı")
plt.show()

# ------------------------------
# EXİK DEĞERLERİ DOLDUR
# ------------------------------
# Eksik değer kontrolü
print("\nEksik Değerler:")
print(data.isnull().sum())

# Sadece sayısal sütunlar için ortalama ile doldur
numeric_columns = data.select_dtypes(include=['float64', 'int64']).columns
data[numeric_columns] = data[numeric_columns].fillna(data[numeric_columns].mean())

# ------------------------------
# ÖZELLİKLERİ (X) VE HEDEF DEĞİŞKENİ (y) AYIR
# ------------------------------
X = data.drop(['name', 'status'], axis=1)  # 'name' kolonunu çıkar
y = data['status']                        # Hedef değişken: Parkinson durumu (1: Parkinson, 0: Sağlıklı)

# ------------------------------
# 1. RANDOM FOREST İLE ÖZELLİK SEÇİMİ
# ------------------------------
rf = RandomForestClassifier(n_estimators=300, random_state=42)
rf.fit(X, y)

# Özellik önem sıralaması
feature_importances = pd.DataFrame({'Feature': X.columns, 'Importance': rf.feature_importances_})
feature_importances = feature_importances.sort_values(by='Importance', ascending=False)

# Görselleştirme
plt.figure(figsize=(10, 6))
plt.barh(feature_importances['Feature'], feature_importances['Importance'], color='skyblue')
plt.gca().invert_yaxis()
plt.title("Random Forest ile Özellik Önem Dereceleri")
plt.xlabel("Önem Derecesi")
plt.show()

# Önemli özellikleri seç
selected_features = feature_importances[feature_importances['Importance'] > 0.01]['Feature']
X_rf_selected = X[selected_features]
print("\nRandom Forest ile Seçilen Özellikler:")
print(selected_features.tolist())



# ------------------------------
# 2. PCA İLE BOYUT AZALTMA
# ------------------------------
pca = PCA(n_components=0.95)  
X_pca = pca.fit_transform(X)
print(f"\nPCA ile Özellik Sayısı {pca.n_components_}'e İndirildi.")

# ------------------------------
# 3. SMOTE İLE VERİ DENGESİZLİĞİNİ GİDERME
# ------------------------------
smote = SMOTE(random_state=42)
X_rf_resampled, y_rf_resampled = smote.fit_resample(X_rf_selected, y)
X_pca_resampled, y_pca_resampled = smote.fit_resample(X_pca, y)

# SMOTE sonrası dağılım
plt.figure(figsize=(6, 4))
pd.Series(y_rf_resampled).value_counts().plot(kind='bar', color=['skyblue', 'salmon'])
plt.title("SMOTE Sonrası Sınıf Dağılımı")
plt.xlabel("Sınıf")
plt.ylabel("Sayı")
plt.show()

# ------------------------------
# 4. SVM MODELLERİNİ EĞİT VE DEĞERLENDİR
# ------------------------------
# Eğitim ve test veri setleri
X_train_rf, X_test_rf, y_train_rf, y_test_rf = train_test_split(X_rf_resampled, y_rf_resampled, test_size=0.3, random_state=42)
X_train_pca, X_test_pca, y_train_pca, y_test_pca = train_test_split(X_pca_resampled, y_pca_resampled, test_size=0.3, random_state=42)

# Standartlaştırma
scaler = StandardScaler()
X_train_rf = scaler.fit_transform(X_train_rf)
X_test_rf = scaler.transform(X_test_rf)
X_train_pca = scaler.fit_transform(X_train_pca)
X_test_pca = scaler.transform(X_test_pca)

# SVM GridSearch ile probability=True olarak ayarla
svm_rf = SVC(random_state=42, probability=True)
svm_pca = SVC(random_state=42, probability=True)

param_grid = {'C': [0.1, 1, 10], 'gamma': ['scale', 'auto', 0.01, 0.1], 'kernel': ['rbf', 'linear']}

# Random Forest seçilmiş özellikler için SVM
grid_rf = GridSearchCV(svm_rf, param_grid, cv=5)
grid_rf.fit(X_train_rf, y_train_rf)
svm_rf = grid_rf.best_estimator_

# PCA sonrası özellikler için SVM
grid_pca = GridSearchCV(svm_pca, param_grid, cv=5)
grid_pca.fit(X_train_pca, y_train_pca)
svm_pca = grid_pca.best_estimator_

# Tahminler
y_pred_rf = svm_rf.predict(X_test_rf)
y_pred_pca = svm_pca.predict(X_test_pca)

# ------------------------------
# 5. SONUÇLARI KARŞILAŞTIR VE KAYDET
# ------------------------------
# RF Seçilmiş Özellikler
results_rf = pd.DataFrame({
    'Gercek_Deger': y_test_rf,
    'Tahmin': y_pred_rf,
    'Sonuc': ['Dogru' if true == pred else 'Yanlis' for true, pred in zip(y_test_rf, y_pred_rf)]
})

# PCA Sonrası
results_pca = pd.DataFrame({
    'Gercek_Deger': y_test_pca,
    'Tahmin': y_pred_pca,
    'Sonuc': ['Dogru' if true == pred else 'Yanlis' for true, pred in zip(y_test_pca, y_pred_pca)]
})

# Veri boyutları kontrolü
print(f"SMOTE Sonrası X_rf_resampled boyutu: {X_rf_resampled.shape}")
print(f"SMOTE Sonrası X_pca_resampled boyutu: {X_pca_resampled.shape}")
print(f"RF Sonuçları Boyutu: {results_rf.shape}")
print(f"PCA Sonuçları Boyutu: {results_pca.shape}") 

# ------------------------------
# 6. Random Forest için Confusion Matrix
# ------------------------------
# Random Forest modelinin tahminlerini yap
rf_predictions = svm_rf.predict(X_test_rf)

# Confusion Matrix hesapla
rf_conf_matrix = confusion_matrix(y_test_rf, rf_predictions)

# Confusion Matrix'i görselleştir
rf_disp = ConfusionMatrixDisplay(confusion_matrix=rf_conf_matrix, display_labels=["Sağlıklı", "Parkinson"])
rf_disp.plot(cmap='Blues')
plt.title("Random Forest - Confusion Matrix")
plt.show()

# ------------------------------
# 7. PCA için Confusion Matrix
# ------------------------------
# PCA modelinin tahminlerini yap
pca_predictions = svm_pca.predict(X_test_pca)

# Confusion Matrix hesapla
pca_conf_matrix = confusion_matrix(y_test_pca, pca_predictions)

# Confusion Matrix'i görselleştir
pca_disp = ConfusionMatrixDisplay(confusion_matrix=pca_conf_matrix, display_labels=["Sağlıklı", "Parkinson"])
pca_disp.plot(cmap='Blues')
plt.title("PCA - Confusion Matrix")
plt.show()
