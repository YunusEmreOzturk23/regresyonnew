# ========================================================
# Beton Basınç Dayanımı Tahmini – SVR, KNN ve LSTM Modelleri
# ========================================================

# 1️⃣ Gerekli kütüphaneler
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, r2_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# 2️⃣ Veri setini yükleme
data_path = r"C:\Users\oztur\PycharmProjects\regresyonnew\Concrete Compressive Strength.csv"
df = pd.read_csv(data_path)

# 3️⃣ Sütun adlarını temizle (baş ve sondaki boşlukları kaldır)
df.columns = df.columns.str.strip()

# 4️⃣ Özellikler ve hedef değişken
X = df.drop('Concrete compressive strength', axis=1).values
y = df['Concrete compressive strength'].values

# 5️⃣ Eğitim ve test verisi bölme
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 6️⃣ Standardizasyon (SVM ve KNN için)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =====================
# 7️⃣ SVR Modeli
# =====================
svr_model = SVR(kernel='rbf', C=100, gamma=0.1, epsilon=0.1)
svr_model.fit(X_train_scaled, y_train)
y_pred_svr = svr_model.predict(X_test_scaled)
print("SVR R2:", r2_score(y_test, y_pred_svr))
print("SVR RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_svr)))

# =====================
# 8️⃣ KNN Modeli
# =====================
knn_model = KNeighborsRegressor(n_neighbors=5)
knn_model.fit(X_train_scaled, y_train)
y_pred_knn = knn_model.predict(X_test_scaled)
print("KNN R2:", r2_score(y_test, y_pred_knn))
print("KNN RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_knn)))

# =====================
# 9️⃣ LSTM Modeli
# =====================

# LSTM için reshape: (samples, timesteps, features)
X_train_lstm = X_train_scaled.reshape((X_train_scaled.shape[0], 1, X_train_scaled.shape[1]))
X_test_lstm = X_test_scaled.reshape((X_test_scaled.shape[0], 1, X_test_scaled.shape[1]))

# LSTM Modeli Tanımlama
lstm_model = Sequential()
lstm_model.add(LSTM(64, input_shape=(X_train_lstm.shape[1], X_train_lstm.shape[2])))
lstm_model.add(Dense(32, activation='relu'))
lstm_model.add(Dense(1))
lstm_model.compile(optimizer='adam', loss='mse')

# Model Eğitimi
lstm_model.fit(X_train_lstm, y_train, epochs=50, batch_size=32, verbose=1)

# Tahmin
y_pred_lstm = lstm_model.predict(X_test_lstm)
print("LSTM R2:", r2_score(y_test, y_pred_lstm))
print("LSTM RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_lstm)))

# ========================================================
# ✅ Tüm modeller tamamlandı
# ========================================================
