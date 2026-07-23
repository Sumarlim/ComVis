import cv2
import numpy as np
import matplotlib.pyplot as plt

object = cv2.imread('/Users/darrensumarlim/Desktop/Coding/ComVis/Sesi 6/box.png')
scene = cv2.imread("/Users/darrensumarlim/Desktop/Coding/ComVis/Sesi 6/box_in_frame.png")

object = cv2.cvtColor(object, cv2.COLOR_BGR2RGB)
scene = cv2.cvtColor(scene, cv2.COLOR_BGR2RGB)

sift = cv2.SIFT_create()
kp_obj, des_obj = sift.detectAndCompute(object, None)
kp_scn, des_scn = sift.detectAndCompute(scene, None)

FLANN_INDEX_KTREE = 1
search_params = dict(check=50)
index_params = dict(algorithm=FLANN_INDEX_KTREE, tree = 5)

flann = cv2.FlannBasedMatcher(index_params, search_params)
matches = flann.knnMatch(des_obj, des_scn, k=2)

matches_mask = []
for _ in range(len(matches)):
    matches_mask.append([0,0])

for i, (m,n) in enumerate(matches):
    if m.distance < 0.7 * n.distance:
        matches_mask[i] = [1,0]

img_result = cv2.drawMatchesKnn(
    object, kp_obj,
    scene, kp_scn,
    matches, None,
    matchColor=[0,255,0], 
    singlePointColor=[0,255,0],
    matchesMask= matches_mask
)

plt.imshow(img_result)
plt.show()

