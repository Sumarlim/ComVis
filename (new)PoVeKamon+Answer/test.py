import cv2
import os
import matplotlib.pyplot as plt
import numpy as np

target_path = '/Users/darrensumarlim/Desktop/Coding/ComVis/(new)PoVeKamon+Answer/Images/Object.png'
data_folder = '/Users/darrensumarlim/Desktop/Coding/ComVis/(new)PoVeKamon+Answer/Images/Data'

def preprocess_v1(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    equ = cv2.equalizeHist(gray)
    blur = cv2.medianBlur(equ, 5)
    return blur

def preprocess_v2(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    equ = cv2.equalizeHist(gray)
    blur = cv2.GaussianBlur(equ, (3,3), 0)
    return blur

def find_best_matches(preprocess_func, title):
    target = cv2.imread(target_path)
    target = cv2.cvtColor(target, cv2.COLOR_BGR2RGB)
    target_pre = preprocess_func(target)

    akaze = cv2.AKAZE_create()
    kp_target, desc_target = akaze.detectAndCompute(target_pre, None)
    desc_target = np.float32(desc_target)

    search_params = dict(check=5)
    index_params = dict(algorithm=1, tree=5)
    flann = cv2.FlannBasedMatcher(index_params, search_params)

    best_matches_count = 0
    best_matches_img = None
    best_matches_title = ""

    for filename in os.listdir(data_folder):
        img_path = os.path.join(data_folder, filename)
        scene = cv2.imread(img_path)
        scene = cv2.cvtColor(scene, cv2.COLOR_BGR2RGB)
        scene_pre = preprocess_func(scene)

        kp_scene, desc_scene = akaze.detectAndCompute(scene_pre, None)
        desc_scene = np.float32(desc_scene)

        matches = flann.knnMatch(desc_target, desc_scene, k=2)

        good = []
        for m, n in matches:
            if m.distance < 0.7 * n.distance:
                good.append([m])

        if len(good) > best_matches_count:
            best_matches_count = len(good)
            best_matches_img = cv2.drawMatchesKnn(
                target, kp_target,
                scene, kp_scene,
                good, None,
                matchColor=[0,255,0],
                singlePointColor=[255,0,0]
            )
            best_matches_title = filename

    plt.figure(figsize=(8,6))
    plt.imshow(best_matches_img)
    plt.title(best_matches_title)
    plt.axis(False)
    plt.show()

find_best_matches(preprocess_v2, "Version1")

target_path = '/Users/darrensumarlim/Desktop/Coding/ComVis/(new)PoVeKamon+Answer/Images/Object2.png'

find_best_matches(preprocess_v1, "Version1")       