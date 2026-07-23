import cv2
import numpy as np
import matplotlib.pyplot as plt

object = cv2.imread('/Users/darrensumarlim/Desktop/Coding/ComVis/Sesi 6/box.png')

#FAST
fast = cv2.FastFeatureDetector_create()
keypoint = fast.detect(object, None)
fast_result = object.copy()

cv2.drawKeypoints(object, keypoint, fast_result, [0,255,0])
fast_result = cv2.cvtColor(fast_result, cv2.COLOR_BGR2RGB)

#ORB
orb = cv2.ORB_create()
keypoint, descriptor = orb.detectAndCompute(object, None)
orb_result = object.copy()
cv2.drawKeypoints(object, keypoint, orb_result, [0,255,0])
orb_result = cv2.cvtColor(orb_result, cv2.COLOR_BGR2RGB)

#Kaze & akaze
kaze = cv2.KAZE_create()
keypoint, descriptor = kaze.detectAndCompute(object, None)
kaze_result = object.copy()
cv2.drawKeypoints(object, keypoint, kaze_result, [0,255,0])
kaze_result = cv2.cvtColor(kaze_result, cv2.COLOR_BGR2RGB)

akaze = cv2.AKAZE_create()
keypoint, descriptor = akaze.detectAndCompute(object, None)
akaze_result = object.copy()
cv2.drawKeypoints(object, keypoint, akaze_result, [0,255,0])
akaze_result = cv2.cvtColor(akaze_result, cv2.COLOR_BGR2RGB)

#sift
sift = cv2.SIFT_create()
keypoint, descriptor = sift.detectAndCompute(object, None)
sift_result = object.copy()
cv2.drawKeypoints(object, keypoint, sift_result, [0,255,0])
sift_result = cv2.cvtColor(sift_result, cv2.COLOR_BGR2RGB)

images = [fast_result, orb_result, kaze_result, akaze_result, sift_result]
titles = ['fast', 'orb', 'kaze', 'akaze', 'sift']

plt.figure(figsize=(6,8))
for i, (curr_img, curr_title) in enumerate(zip(images, titles)):
    plt.subplot(3,2,i+1)
    plt.imshow(curr_img)
    plt.title(curr_title)
    plt.axis(False)

plt.show()