import cv2
import os
import numpy as np
import joblib
from skimage.feature import hog, local_binary_pattern
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import random

TRAIN_DIR = r"fruits-360_100x100\fruits-360\Training"
IMG_SIZE = (64, 64)
R = 2
P = 8 * R

def cargar_datos(data_dir):
    X, y = [], []
    clases = []
    for root, _, files in os.walk(data_dir):
        imgs = [f for f in files if f.lower().endswith((".jpg", ".png", ".jpeg", ".bmp"))]
        if len(imgs) == 0:
            continue
        clase = os.path.basename(root).split()[0]  # Normalizar subclases: 'Apple 10' -> 'Apple'
        if clase not in clases:
            clases.append(clase)
        idx = clases.index(clase)
        for f in imgs:
            path = os.path.join(root, f)
            img = cv2.imread(path, cv2.IMREAD_COLOR)
            if img is None:
                continue
            img = cv2.resize(img, IMG_SIZE)
            X.append(img)
            y.append(idx)
    return np.array(X), np.array(y), clases

def balancear_clases(X, y):
    clases_unicas = np.unique(y)
    n_min = min([np.sum(y == c) for c in clases_unicas])
    X_bal, y_bal = [], []
    for c in clases_unicas:
        idxs = np.where(y == c)[0]
        idxs = np.random.choice(idxs, n_min, replace=False)
        X_bal.extend(X[idxs])
        y_bal.extend(y[idxs])
    return np.array(X_bal), np.array(y_bal)

def extraer_HOG(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return hog(gray, orientations=9, pixels_per_cell=(16,16),
               cells_per_block=(2,2), block_norm='L2-Hys')

def extraer_LBP(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lbp = local_binary_pattern(gray, P, R, method="uniform")
    hist,_ = np.histogram(lbp.ravel(), bins=np.arange(0, P+3), range=(0,P+2))
    hist = hist.astype("float")
    hist /= (hist.sum()+1e-6)
    return hist

def extraer_ColorHist(img):
    hist = cv2.calcHist([img], [0,1,2], None, [8,8,8], [0,256,0,256,0,256])
    hist = cv2.normalize(hist, hist).flatten()
    return hist

def entrenar(nombre, Xf, y, clases):
    Xtr, Xte, Ytr, Yte = train_test_split(Xf, y, test_size=0.2, stratify=y, random_state=42)
    clf = LinearSVC(max_iter=10000)
    clf.fit(Xtr, Ytr)
    Yp = clf.predict(Xte)
    acc = accuracy_score(Yte, Yp)
    print("\n", nombre, "Accuracy:", acc)
    print(classification_report(Yte, Yp, zero_division=0, target_names=clases))
    cm = confusion_matrix(Yte, Yp)
    plt.figure(figsize=(10,8))
    sns.heatmap(cm, annot=False, cmap="Blues")
    plt.title(nombre)
    plt.show()
    joblib.dump(clf, f"modelos/modelo_{nombre}.pkl")
    return acc

if __name__ == "__main__":
    print("Cargando dataset...")
    X, y, clases = cargar_datos(TRAIN_DIR)
    print("Imágenes:", len(X), "| Clases:", len(clases))

    print("Balanceando clases...")
    X, y = balancear_clases(X, y)
    print("Nuevas imágenes:", len(X))

    print("Extrayendo HOG...")
    X_hog = np.array([extraer_HOG(img) for img in X])
    print("Extrayendo LBP...")
    X_lbp = np.array([extraer_LBP(img) for img in X])
    print("Extrayendo Color Histogram...")
    X_color = np.array([extraer_ColorHist(img) for img in X])

    print("Entrenando SVM HOG...")
    acc_hog = entrenar("HOG", X_hog, y, clases)
    print("Entrenando SVM LBP...")
    acc_lbp = entrenar("LBP", X_lbp, y, clases)
    print("Entrenando SVM ColorHist...")
    acc_color = entrenar("ColorHist", X_color, y, clases)

    joblib.dump(clases, "modelos/clases.pkl")
    with open("modelos/clases.txt","w",encoding="utf-8") as f:
        for c in clases:
            f.write(c + "\n")

    plt.bar(["HOG","LBP","ColorHist"], [acc_hog, acc_lbp, acc_color])
    plt.title("Comparación Accuracy")
    plt.show()
    print("Proceso completado ✅")
