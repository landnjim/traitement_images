import cv2
import matplotlib.pyplot as plt
import numpy as np

# === 1. Charger l'image ===
img = cv2.imread("images4.PNG")   # <-- Mets ici le chemin de ton image
img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# === 2. Appliquer l'égalisation d'histogramme ===
img_equalized = cv2.equalizeHist(img_gray)



# === 3. Fonction pour tracer un histogramme ===
def plot_histogram(image, title):
    plt.figure(figsize=(5,3))
    plt.hist(image.ravel(), bins=256, range=[0,256], color='black')
    plt.title(title)
    plt.xlabel("Intensité")
    plt.ylabel("Nombre de pixels")
    plt.show()




# === 4. Afficher les images avant/après ===
plt.figure(figsize=(14,6))

plt.subplot(1,2,1)
plt.imshow(img_gray, cmap='gray')
plt.title("Image originale (gris)")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(img_equalized, cmap='gray')
plt.title("Image égalisée")
plt.axis("off")

plt.show()





# === 5. Afficher les histogrammes ===
plot_histogram(img_gray, "Histogramme original")
plot_histogram(img_equalized, "Histogramme après égalisation")
