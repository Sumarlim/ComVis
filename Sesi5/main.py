# Feature Detection - mendapatkan ciri khas atau informasi 

# Harris 
# 1. pixel di area yang di =detect itu (flat) tidak dianggap corner
# 2. perubahan pixel ~~ terhadap satu arah -> dianggap sebagai edge
# 3. ~~~ dua arah -> corner 

import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread("/Users/darrensumarlim/Desktop/Coding/ComVis/Sesi6/pert5 2/chess.png")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

#Harris (Tanpa Subpix) - float 32

gray = np.float32(gray)
harris = cv2.cornerHarris(gray, 2, 5, 0.04)

# cv2.imshow("harris", harris)
# cv2.waitKey(0)

# nimpa image OG, image harris
harris_result = img.copy()
harris_result[harris > 0.01 * harris.max()] = [0,0,255]

# plt.imshow(harris_result)
# plt.show()

#threshold
_, threshold = cv2.threshold(harris, 0.01 * harris.max(), 255, cv2.THRESH_BINARY)

threshold = np.uint8(threshold)

#centroids
_,_,_, centroids = cv2.connectedComponentsWithStats(threshold)

#creteria
criteria = (cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 100, 0.001)

centroids = np.float32(centroids)
# Harris Subpix
harris_subprix = cv2.cornerSubPix(gray, centroids, (5,5), (-1,-1), criteria)

# plt.imshow(harris_subprix)
# plt.show()

harris_subprix_result = img.copy()
centroids = np.int16(centroids)
corners = np.int16(harris_subprix)

for c in centroids:
    corner_x = c[0]
    corner_y = c[1]
    harris_subprix_result[corner_y, corner_x] = [0, 0, 255]

for c in corners:
    corner_x = c[0]
    corner_y = c[1]
    harris_subprix_result[corner_y, corner_x] = [0, 0, 255]

# plt.imshow(harris_subprix_result)
# plt.show()

# FAST
# 1 pixel tengah
# 16 pixel disekitar pixel tersebut
# N pixel yang berurutan -> dianggap corner

# ORB -> FAST but better
# O -> Oriented
# R -> Rotated
# B -> BRIEF (Binary Robust Independent Elementary Features) Image Descriptor

import os
directory = "/Users/darrensumarlim/Desktop/Coding/ComVis/Sesi6/pert5 2/images"
for i, file_name in enumerate(os.listdir(directory)):
    # print(f"{directory}/{file_name}")
    img = cv2.imread(f"{directory}/{file_name}")

    fast = cv2.FastFeatureDetector_create()
    orb = cv2.ORB_create()

    fast_result = img.copy()
    keypoints = fast.detect(img, None)
    cv2.drawKeypoints(img, keypoints, fast_result, (0,0,255))
    fast_result = cv2.cvtColor(fast_result, cv2.COLOR_BGR2RGB)


    orb_result = img.copy()
    keypoints = orb.detect(img, None)
    cv2.drawKeypoints(img, keypoints, orb_result, (255,0,0))
    orb_result = cv2.cvtColor(orb_result, cv2.COLOR_BGR2RGB)

    plt.subplot(len(os.listdir(directory)), 2, i*2+1)
    plt.imshow(fast_result)
    plt.title("FAST")

    plt.subplot(len(os.listdir(directory)), 2, i*2+2)
    plt.imshow(orb_result)
    plt.title("ORB")

plt.show()