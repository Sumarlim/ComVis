import cv2
import matplotlib.pyplot as plt
import numpy as np

# read image-nya
img = cv2.imread('/Users/darrensumarlim/Desktop/Coding/ComVis/(new)PoVeKamon+Answer/Images/Object.png')

# resize image
scale = 0.5
width = int(img.shape[1] * scale)
height = int(img.shape[0] * scale)
print(height)
dim = (width, height)

# scale image-nya
img_resized = cv2.resize(img, dim, cv2.INTER_AREA)

# ubah jadi grayscale (bakal jadi 2D array image-nya, awalnya 3D soalnya BGR)
gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)

# count pixels for each intensity (manual histogram)
intensity_counter = np.zeros(256, dtype=int)
for i in range(height):
    for j in range(width):
        intensity_counter[gray[i][j]] += 1  # ← gunakan gray, bukan img_resized

# histogram equalization
equalized = cv2.equalizeHist(gray)
equalized_counter = np.zeros(256, dtype=int)
for i in range(height):
    for j in range(width):
        equalized_counter[equalized[i][j]] += 1

# plotting histogram sebelum dan sesudah
plt.figure(1, (16, 8))

plt.subplot(1, 2, 1)
plt.plot(intensity_counter, 'g.', label='Before Equalization')
plt.legend(loc='upper right')
plt.ylabel('Quantity')
plt.xlabel('Intensity')

plt.subplot(1, 2, 2)
plt.plot(equalized_counter, 'g.', label='After Equalization')
plt.legend(loc='upper right')
plt.ylabel('Quantity')
plt.xlabel('Intensity')

plt.show()

# tampilkan perbandingan gambar sebelum & sesudah equalization
cv2.imshow('Comparison', np.hstack((gray, equalized)))
cv2.waitKey(0)
cv2.destroyAllWindows()