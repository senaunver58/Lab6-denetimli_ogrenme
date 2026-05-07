import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist, fashion_mnist, cifar10
from sklearn.metrics import confusion_matrix

# ==========================================
# UYGULAMA 1: VERİ KÜMESİ ANATOMİSİ VE NORMALİZASYON
# ==========================================

# 1. Veri setlerini yüklüyoruz
(x_train_m, y_train_m), (x_test_m, y_test_m) = mnist.load_data()
(x_train_f, y_train_f), (x_test_f, y_test_f) = fashion_mnist.load_data()
(x_train_c, y_train_c), (x_test_c, y_test_c) = cifar10.load_data()

# 2. .shape özniteliklerini karşılaştırıyoruz
print("--- Veri Seti Boyutları ---")
print(f"MNIST (Rakamlar): {x_train_m.shape}")          # (60000, 28, 28) -> Siyah Beyaz
print(f"Fashion-MNIST: {x_train_f.shape}")            # (60000, 28, 28) -> Siyah Beyaz
print(f"CIFAR-10: {x_train_c.shape}")                 # (50000, 32, 32, 3) -> Renkli (RGB)

# 3. Normalizasyon: 0-255 arasını 0-1 arasına çekiyoruz
# Bu işlem Gradyan İnişi sırasında gradyanların aşırı büyümesini veya kaybolmasını engeller.
x_train_m, x_test_m = x_train_m / 255.0, x_test_m / 255.0
x_train_f, x_test_f = x_train_f / 255.0, x_test_f / 255.0
x_train_c, x_test_c = x_train_c / 255.0, x_test_c / 255.0

# Keras Conv2D katmanı (Y, X, Kanal) beklediği için siyah-beyaz setlere kanal boyutu ekliyoruz
x_train_m = np.expand_dims(x_train_m, -1)
x_test_m = np.expand_dims(x_test_m, -1)
x_train_f = np.expand_dims(x_train_f, -1)
x_test_f = np.expand_dims(x_test_f, -1)

# ==========================================
# UYGULAMA 2: CONV2D VE PADDING STRATEJİLERİ
# ==========================================
print("\n--- Uygulama 2: Model Özetleri ile Boyut Doğrulama ---")

# Tablo 1: 28x28x1, Kernel 3x3, Stride 1, Padding 'valid'
model1 = models.Sequential([layers.Conv2D(1, (3,3), strides=1, padding='valid', input_shape=(28,28,1))])
print("\nModel 1 (Valid):")
model1.summary() # Beklenen çıktı: 26x26 (28-3+1)

# Tablo 2: 28x28x1, Kernel 3x3, Stride 1, Padding 'same'
model2 = models.Sequential([layers.Conv2D(1, (3,3), strides=1, padding='same', input_shape=(28,28,1))])
print("\nModel 2 (Same):")
model2.summary() # Beklenen çıktı: 28x28 (Girdi korunur)

# Tablo 3: 32x32x3, Kernel 5x5, Stride 2, Padding 'valid'
model3 = models.Sequential([layers.Conv2D(1, (5,5), strides=2, padding='valid', input_shape=(32,32,3))])
print("\nModel 3 (Stride 2):")
model3.summary() # Beklenen çıktı: 14x14 floor((32-5)/2)+1

# ==========================================
# UYGULAMA 3: POOLING VS STRIDE 2
# ==========================================
print("\n--- Uygulama 3: Bilgi Azaltma Yöntemleri ---")

# Yöntem A: MaxPooling Kullanımı
model_pool = models.Sequential([
    layers.Conv2D(16, (3,3), activation='relu', input_shape=(28,28,1)),
    layers.MaxPooling2D((2,2)) # Sabit kural: En büyük değeri al
])

# Yöntem B: Stride=2 Kullanımı
model_stride = models.Sequential([
    layers.Conv2D(16, (3,3), strides=2, padding='same', activation='relu', input_shape=(28,28,1)) 
    # Öğrenilebilir altörnekleme: Hangi bilginin kalacağına ağırlıklarla karar verilir
])

print("MaxPooling Modeli Çıktısı:", model_pool.output_shape)
print("Stride=2 Modeli Çıktısı:", model_stride.output_shape)

# ==========================================
# UYGULAMA 4: UÇTAN UCA SINIFLANDIRMA (FASHION-MNIST)
# ==========================================
print("\n--- Uygulama 4: Fashion-MNIST Eğitimi Başlıyor ---")

# Mimariyi kuruyoruz
model_final = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(10, activation='softmax')
])

model_final.compile(optimizer='adam',
                    loss='sparse_categorical_crossentropy',
                    metrics=['accuracy'])

# Modeli eğitiyoruz
model_final.fit(x_train_f, y_train_f, epochs=5, batch_size=64, validation_split=0.1)

# Tahminleri alıyoruz
y_pred = np.argmax(model_final.predict(x_test_f), axis=-1)

# Confusion Matrix (Hata Matrisi) Çizimi
cm = confusion_matrix(y_test_f, y_pred)
class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.xlabel('Tahmin Edilen')
plt.ylabel('Gerçek')
plt.title('Fashion-MNIST Hata Matrisi')
plt.show()

print("\n--- Analiz ---")
print("Model T-shirt ve Shirt sınıflarını karıştırıyor çünkü her ikisi de benzer kenar çizgilerine")
print("ve benzer silüetlere sahiptir. 28x28 çözünürlükte yaka veya düğme detayları kaybolmaktadır.")