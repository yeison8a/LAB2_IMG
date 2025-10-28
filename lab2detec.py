import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import cv2
import numpy as np
import joblib
from skimage.feature import hog, local_binary_pattern

IMG_SIZE = (64, 64)
R = 2
P = 8 * R

model_hog = joblib.load("modelos/modelo_HOG.pkl")
model_lbp = joblib.load("modelos/modelo_LBP.pkl")
model_color = joblib.load("modelos/modelo_ColorHist.pkl")
clases = joblib.load("modelos/clases.pkl")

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

def predecir(ruta, descriptor):
    img = cv2.imread(ruta)
    img = cv2.resize(img, IMG_SIZE)

    if descriptor == "HOG":
        feat = extraer_HOG(img).reshape(1,-1)
        pred = model_hog.predict(feat)[0]
    elif descriptor == "LBP":
        feat = extraer_LBP(img).reshape(1,-1)
        pred = model_lbp.predict(feat)[0]
    else:
        feat = extraer_ColorHist(img).reshape(1,-1)
        pred = model_color.predict(feat)[0]

    clase = clases[pred]
    return clase

def cargar_imagen():
    path = filedialog.askopenfilename(filetypes=[("Imagen","*.jpg;*.png;*.jpeg")])
    if not path:
        return
    descriptor = var_descriptor.get()
    clase = predecir(path, descriptor)
    lbl_result.config(text=f"Predicción ({descriptor}): {clase}")

    im = Image.open(path).resize((200,200))
    imgtk = ImageTk.PhotoImage(im)
    canvas.img = imgtk
    canvas.create_image(100,100,image=imgtk)

root = tk.Tk()
root.title("Clasificador de Frutas")

var_descriptor = tk.StringVar(value="HOG")
tk.Radiobutton(root, text="HOG", variable=var_descriptor, value="HOG").pack(anchor="w")
tk.Radiobutton(root, text="LBP", variable=var_descriptor, value="LBP").pack(anchor="w")
tk.Radiobutton(root, text="Color Histogram", variable=var_descriptor, value="ColorHist").pack(anchor="w")

tk.Button(root, text="Cargar imagen", command=cargar_imagen).pack(pady=5)

lbl_result = tk.Label(root, text="Predicción:", font=("Arial",14))
lbl_result.pack()

canvas = tk.Canvas(root, width=200, height=200, bg="gray")
canvas.pack(pady=5)

root.mainloop()
