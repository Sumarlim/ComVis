#import library 

import cv2
import numpy as np
import matplotlib.pyplot as plt

object = cv2.imread('/Users/darrensumarlim/Desktop/Coding/ComVis/Sesi 6/box.png')

#fast
fast = cv2.FastFeatureDetector_create()
keypoints = fast.detect(object, None)
fast_reslut = object.copy()
cv2.drawKeypoints(object, keypoints, fast_reslut, [255,0,0])
fast_result = cv2.cvtColor(fast_reslut, cv2.COLOR_BGR2RGB)

#orb
orb = cv2.ORB_create()
keypoints = orb.detect(object, None)
orb_reslut = object.copy()
cv2.drawKeypoints(object, keypoints, orb_reslut, [255,0,0])
orb_result = cv2.cvtColor(orb_reslut, cv2.COLOR_BGR2RGB)
                          
#kaze & akaze
kaze = cv2.KAZE_create()
keypoints = kaze.detect(object, None)
kaze_reslut = object.copy()
cv2.drawKeypoints(object, keypoints, kaze_reslut, [255,0,0])
kaze_result = cv2.cvtColor(kaze_reslut, cv2.COLOR_BGR2RGB)

akaze = cv2.AKAZE_create()
keypoints = akaze.detect(object, None)
akaze_reslut = object.copy()
cv2.drawKeypoints(object, keypoints, akaze_reslut, [255,0,0])
akaze_result = cv2.cvtColor(akaze_reslut, cv2.COLOR_BGR2RGB)

#sift
sift = cv2.SIFT_create()
keypoints = sift.detect(object, None)
sift_reslut = object.copy()
cv2.drawKeypoints(object, keypoints, sift_reslut, [255,0,0])
sift_result = cv2.cvtColor(sift_reslut, cv2.COLOR_BGR2RGB)

#plotting 
images = [fast_result, orb_result, kaze_result, akaze_result, sift_result]
titles = ["fast", "orb", "kaze", "akaze", "sift"]

plt.figure(figsize=(6,8))
for i, (curr_img, curr_title) in enumerate(zip(images,titles)):
    plt.subplot(3, 2, i+1)
    plt.imshow(curr_img)
    plt.title(curr_title)
    plt.axis(False)
plt.show()