# Grayscale -> simplify gambar: 3 Channel warna, jadi 1
# reduce resource consumption jadi 1/3 dari original

import cv2
img = cv2.imread("/Users/darrensumarlim/Desktop/Coding/ComVis/Sesi 3/sudoku.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

cv2.imshow("GRAY", gray)
cv2.waitKey(0)

'''
1. Binary : Mengubah semua pixel yang intensitynya itu diatas(T) menjadi putih (255), kalau intensity dibawah (T) pixel diubah menjadi hitam
2. Binary_Inverse : Vice versa dari binary
3. Tozero : ngubah pixel yang intensitynya itu dibawah (T) jadi hitam (0), sedangkan yang diatas()
4. Tozero_inverse
5. trunc (Truncate) : intensity pixel diatas(T), maka intensity diubah sesuai (T)
6. Otsu : dia bakal menentukan (T) terbaik sendiri
7. Adaptive : bakal hitung (T) masing - masing pixel berdasarkan pixel disekitarnya
'''

adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)

_, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

_, binary_inv = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)

_, tozero = cv2.threshold(gray, 127, 255, cv2.THRESH_TOZERO)

_, tozero_inv = cv2.threshold(gray, 127, 255, cv2.THRESH_TOZERO_INV)

_, trunc = cv2.threshold(gray, 127, 255, cv2.THRESH_TRUNC)

_, otsu = cv2.threshold(gray, 127, 255, cv2.THRESH_OTSU)

import matplotlib.pyplot as plt

image = [binary
,binary_inv
,tozero
,tozero_inv
,trunc
,otsu
,adaptive]

titles = ["binary"
,"binary_inv"
,"tozero"
,"tozero_inv"
,"trunc"
,"otsu"
,"adaptive"]

#cv2 -> BRG
#plt -> RGB
# for index, (image, title) in enumerate(zip (image, titles)):
#     plt.subplot(3, 3, (index+1))
#     plt.imshow(image, "gray")
#     plt.title(title)

# plt.show()

# Filtering -> Blur
# Reduce noise

'''
1. mean
2. gausian
3. bilateral
4. median
'''
import numpy as np

def manual_mean(img, ksize):
    offset = ksize - 1
    np_img = np.array(img)

    for i in range (np_img.shape[0] - offset):
        for j in range(np_img.shape[1] - offset):
            arr = np.array(np_img[i:(i+ksize), j:(j+ksize)]).flatten()
            mean = np.mean(arr)
            np_img[i+(ksize//2), j+(ksize//2)] = mean
        
    return np_img

manual = manual_mean(img, 11)

mean = cv2.blur(img, (11, 11))
gaussian = cv2.GaussianBlur(img, (11,11), 5.0)
median = cv2.medianBlur(img, 11)
bilateral = cv2.bilateralFilter(img, 5, 100.0, 100.0)

blur_images = [mean
,gaussian
,median
,bilateral
,manual]

blur_titles = ["mean"
,"gaussian"
,"median"
,"bilateral"
,"manual"]

for index, (image, title) in enumerate(zip (blur_images, blur_titles)):
    plt.subplot(3, 3, (index+1))
    plt.imshow(image, "gray")
    plt.title(title)

plt.show()