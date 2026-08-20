import os

import cv2
import matplotlib.pyplot as plt
import numpy as np



# 1. GÖRÜNTÜNÜN OKUNMASI
# Görüntünün bulunduğu dosya yolunu belirler.
image_path = "images/sample.jpg"

# Görüntüyü diskten okur.
image = cv2.imread(image_path)

# Görüntünün başarılı şekilde okunup okunmadığını kontrol eder.
if image is None:
    raise FileNotFoundError(
        f"Görüntü bulunamadı: {image_path}"
    )

print("Görüntü başarıyla okundu.")

# 2. GÖRÜNTÜNÜN GÖRÜNTÜLENMESİ

# Orijinal görüntüyü ekranda gösterir.
cv2.imshow(
    "Original Image",
    image
)

# Herhangi bir tuşa basılmasını bekler.
cv2.waitKey(0)

# Açılan OpenCV pencerelerini kapatır.
cv2.destroyAllWindows()

# 3. GÖRÜNTÜ BOYUTLARININ İNCELENMESİ

# Görüntünün yükseklik, genişlik ve kanal bilgilerini alır.
height, width, channels = image.shape

# Görüntü bilgilerini terminale yazdırır.
print("\n--- Görüntü Bilgileri ---")
print(f"Genişlik       : {width} px")
print(f"Yükseklik      : {height} px")
print(f"Kanal sayısı   : {channels}")
print(f"Veri tipi      : {image.dtype}")
print(f"Shape           : {image.shape}")

# 4. YENİDEN BOYUTLANDIRMA

# Görüntüyü 640x360 boyutuna getirir.
resized_image = cv2.resize(
    image,
    (640, 360)
)

# Yeni görüntünün boyutunu terminale yazdırır.
print("\n--- Resize Sonrası ---")
print(f"Yeni shape: {resized_image.shape}")

# Resize edilmiş görüntüyü gösterir.
cv2.imshow(
    "Resized Image",
    resized_image
)

cv2.waitKey(0)
cv2.destroyAllWindows()

# 5. CROP - KIRPMA

# Resize edilmiş görüntünün yüksekliğini ve genişliğini alır.
resized_height, resized_width = resized_image.shape[:2]

# Görüntünün yatay olarak %20 ile %80 arasındaki bölümünü belirler.
x1 = int(resized_width * 0.20)
x2 = int(resized_width * 0.80)

# Görüntünün dikey olarak %20 ile %80 arasındaki bölümünü belirler.
y1 = int(resized_height * 0.20)
y2 = int(resized_height * 0.80)

# Belirlenen bölgeyi görüntüden kırpar.
cropped_image = resized_image[
    y1:y2,
    x1:x2
]

# Kırpılmış görüntüyü gösterir.
cv2.imshow(
    "Cropped Image",
    cropped_image
)

cv2.waitKey(0)
cv2.destroyAllWindows()

# 6. BGR -> RGB DÖNÜŞÜMÜ

# OpenCV'nin BGR görüntüsünü RGB görüntüye dönüştürür.
rgb_image = cv2.cvtColor(
    resized_image,
    cv2.COLOR_BGR2RGB
)

# RGB görüntüyü matplotlib ile gösterir.
plt.imshow(rgb_image)

# Eksenleri gizler.
plt.axis("off")

# Görüntü başlığını belirler.
plt.title("RGB Image")

# Görüntüyü ekranda gösterir.
plt.show()

# 7. GRAYSCALE DÖNÜŞÜMÜ

# Renkli görüntüyü grayscale görüntüye dönüştürür.
gray_image = cv2.cvtColor(
    resized_image,
    cv2.COLOR_BGR2GRAY
)

# Grayscale görüntüyü gösterir.
cv2.imshow(
    "Grayscale Image",
    gray_image
)

cv2.waitKey(0)
cv2.destroyAllWindows()

# Renkli ve grayscale görüntülerin boyutlarını karşılaştırır.
print("\n--- Renkli / Grayscale ---")
print(f"Renkli görüntü    : {resized_image.shape}")
print(f"Grayscale görüntü : {gray_image.shape}")

# 8. NORMALIZE ETME

# Normalize öncesindeki piksel değerlerini gösterir.
print("\n--- Normalize Öncesi ---")
print(f"Minimum değer : {resized_image.min()}")
print(f"Maximum değer : {resized_image.max()}")
print(f"Veri tipi     : {resized_image.dtype}")

# Görüntüyü float32 veri tipine dönüştürür.
normalized_image = resized_image.astype(
    np.float32
)

# Piksel değerlerini 0-1 aralığına getirir.
normalized_image = normalized_image / 255.0

# Normalize sonrasındaki değerleri gösterir.
print("\n--- Normalize Sonrası ---")
print(f"Minimum değer : {normalized_image.min()}")
print(f"Maximum değer : {normalized_image.max()}")
print(f"Veri tipi     : {normalized_image.dtype}")

# 9. BLUR / FİLTRELEME

# Görüntüye Gaussian Blur uygular.
blurred_image = cv2.GaussianBlur(
    resized_image,
    (15, 15),
    0
)

# Orijinal görüntüyü gösterir.
cv2.imshow(
    "Original",
    resized_image
)

# Blur uygulanmış görüntüyü gösterir.
cv2.imshow(
    "Gaussian Blur",
    blurred_image
)

cv2.waitKey(0)
cv2.destroyAllWindows()


# 10. ÇIKTI KLASÖRÜNÜN OLUŞTURULMASI

# outputs klasörü yoksa oluşturur.
os.makedirs(
    "outputs",
    exist_ok=True
)


# 11. İŞLENMİŞ GÖRÜNTÜLERİN KAYDEDİLMESİ

# Resize edilmiş görüntüyü kaydeder.
cv2.imwrite(
    "outputs/resized.jpg",
    resized_image
)

# Crop edilmiş görüntüyü kaydeder.
cv2.imwrite(
    "outputs/cropped.jpg",
    cropped_image
)

# Grayscale görüntüyü kaydeder.
cv2.imwrite(
    "outputs/grayscale.jpg",
    gray_image
)

# Blur uygulanmış görüntüyü kaydeder.
cv2.imwrite(
    "outputs/blurred.jpg",
    blurred_image
)

# RGB görüntüyü kaydetmeden önce tekrar BGR formatına çevirir.
cv2.imwrite(
    "outputs/rgb.jpg",
    cv2.cvtColor(
        rgb_image,
        cv2.COLOR_RGB2BGR
    )
)


# 12. TAMAMLANDI

print("\nGörüntü işleme işlemleri tamamlandı.")
print("Çıktılar outputs klasörüne kaydedildi.")