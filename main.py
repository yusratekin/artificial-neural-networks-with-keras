# %% veri setinin iceriye aktarilmasi ve preprocessing

import numpy as np
import matplotlib.pyplot as plt

# Keras modülleri: MNIST veri seti, one-hot dönüşümü, callback'ler ve temel ANN bileşenleri
from keras.datasets import mnist                  # MNIST veri setini yüklemek için
from keras.utils import to_categorical            # Etiketleri (0-9) one-hot vektörlere çevirmek için
from keras.callbacks import EarlyStopping, ModelCheckpoint  # Erken durdurma ve en iyi modeli kaydetme
from keras.models import Sequential               # Sıralı (katman katman) model
from keras.layers import Dense                    # Tam bağlı katman

from keras.models import load_model               # Kaydedilmiş modeli tekrar yüklemek için (ileride gerekirse)

import warnings
warnings.filterwarnings('ignore')                 # Uyarıları bastır (görsel gürültüyü azaltmak için)

# --- Veri Yükleme ---
# mnist veri seti: (x_train, y_train) ve (x_test, y_test) olarak ikiye ayrılmış halde gelir.
# x_*: 28x28 gri seviye görüntüler, y_*: 0-9 arası sınıf etiketleri
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# --- İlk örnekleri görselleştirme ---
plt.figure(figsize=(10, 5))
for i in range(6):
    plt.subplot(2, 3, i + 1)
    plt.imshow(x_train[i], cmap='gray')                   # Görüntüyü gri tonlamada göster
    plt.title(f"index: {i}, label: {y_train[i]}")         # Üst başlığa indeks ve etiketi yaz
    plt.axis('off')                                       # Eksenleri kapat
plt.show()

# --- Normalizasyon ve Düzleştirme ---
# Piksel değerleri 0-255 aralığındadır; 0-1 aralığına ölçeklemek öğrenmeyi hızlandırır/stabilize eder.
# Ayrıca 28x28 görüntüyü (784,) vektörüne çeviriyoruz (Dense katmanları vektör bekler).
x_train = x_train.reshape((x_train.shape[0], x_train.shape[1] * x_train.shape[2])).astype('float32') / 255.0
x_test  = x_test.reshape((x_test.shape[0],  x_test.shape[1]  * x_test.shape[2])).astype('float32')  / 255.0

# --- Etiketleri One-Hot'a Çevirme ---
# 0-9 arası sınıfları boyutu 10 olan vektörlere dönüştür (ör: "3" -> [0,0,0,1,0,0,0,0,0,0])
y_train = to_categorical(y_train, 10)  # 10 sınıf
y_test  = to_categorical(y_test,  10)

# %% ANN modelinin olusturulmasi ve derlenmesi

model = Sequential()  # Sıralı model başlat

# Giriş katmanı + 1. gizli katman:
# - Girdi boyutu: 28*28=784
# - Nöron sayısı: 512
# - Aktivasyon: ReLU (doğrusal olmayanlık ve gradyan sorunlarına karşı iyi pratik)
model.add(Dense(512, activation='relu', input_shape=(28 * 28,)))

# 2. gizli katman:
# - Nöron sayısı: 256
# - Aktivasyon: tanh (farklı bir aktivasyon denemesi)
model.add(Dense(256, activation='tanh'))

# Çıkış katmanı:
# - 10 sınıf için 10 nöron
# - Çok sınıflı sınıflandırmada softmax kullanılır
model.add(Dense(10, activation='softmax'))

# Modelin özetini yazdır (katmanlar, parametre sayıları vs.)
model.summary()

# --- Derleme (compile) ---
# - optimizer='adam' : adaptif öğrenme oranlı, pratik ve güçlü bir optimizasyon algoritması
# - loss='categorical_crossentropy' : çok sınıflı sınıflandırma için uygun kayıp fonksiyonu
# - metrics=['accuracy'] : doğruluk metriğini takip et
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# %% Callback'lerin tanimlanmasi ve ANN egitilmesi

# Erken durdurma:
# - monitor='val_loss' : doğrulama kaybını izle
# - patience=3 : 3 epoch iyileşme olmazsa durdur
# - restore_best_weights=True : en iyi ağırlıkları geri yükle
early_stopping = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

# ModelCheckpoint:
# - En iyi (val_loss'a göre) modeli diske kaydeder.
# Not: .h5 formatı için sistemde h5py kurulu olmalı (aksi halde "pip install h5py").
chekpoint = ModelCheckpoint('ann_best_model.h5', monitor='val_loss', save_best_only=True)

# --- Eğitim ---
# epochs=10        : Veri seti 10 kez (tam tur) görünecek
# batch_size=60    : Her adımda 60 örnek ile ağırlıklar güncellenecek
# validation_split=0.2 : Eğitim verisinin %20'si doğrulama için ayrılacak
# callbacks=[...]  : Erken durdurma ve en iyi modeli kaydetme aktif
history = model.fit(
        x_train, y_train,
        epochs=10,
        batch_size=60,
        validation_split=0.2,              # Doğrulama ayrımı (overfitting'i izlemek için)
        callbacks=[early_stopping, chekpoint]
    )

# %% Model evaluation, gorsellestirme, model save and load

# Test verisi ile model performansini degerlendirme
# Evaluate: modelin test verisi uzerindeki loss (test_loss) ve accuracy (test_acc) hesaplar
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f'Test acc: {test_acc}, test loss: {test_loss}')

# training and validation accuracy gorsellestir
plt.figure()
plt.plot(history.history['accuracy'],marker = 'o',  label = 'Training Accuracy')       # Eğitim doğruluğu
plt.plot(history.history['val_accuracy'], marker= 'o', label = 'Validation Accuracy')  # Doğrulama doğruluğu
plt.title('ANN Accuracy on MNIST Data Set')
plt.xlabel('Epochs')
plt.ylabel('Acc')
plt.legend()
plt.grid(True)
plt.show()

# Training and validation loss gorsellestirme'
plt.figure()
plt.plot(history.history['loss'], marker = 'o', label = 'Training Loss')               # Eğitim kaybı
plt.plot(history.history['val_loss'], marker = 'o', label = 'Validation Loss')         # Doğrulama kaybı
plt.title('AN loss on MNIST Data Set')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.show()

# Modeli kaydet
# Not: Keras 3'te .keras uzantısı tercih edilir; .h5 için h5py gerekir.
model.save('final_mnist_ann_model.h5')
loaded_model = load_model('final_mnist_ann_model.h5')     # Kaydedilen modeli geri yükle

# Yüklenen modelin test performansı (doğrulama)
test_loss, test_acc = loaded_model.evaluate(x_test, y_test)
print(f'Loaded Model Result -> Test acc: {test_acc}, test loss: {test_loss}')
