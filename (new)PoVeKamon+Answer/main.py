import numpy as np
import cv2 
import matplotlib.pyplot as plt
import os

target_path = '/Users/darrensumarlim/Desktop/Coding/ComVis/(new)PoVeKamon+Answer/Images/Object.png'

data_path = '/Users/darrensumarlim/Desktop/Coding/ComVis/(new)PoVeKamon+Answer/Images/Data'

def preprocess_v1(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    equ = cv2.equalizeHist(gray)
    blur = cv2.medianBlur(equ, ksize=5)
    return blur

def preprocess_v1(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    equ = cv2.equalizeHist(gray)
    blur = cv2.GaussianBlur(equ, (3,3), 0)
    return blur

def best_matches_img(preprocess_func, title):
    target = cv2.imread(target_path)
    target = cv2.cvtColor(target, cv2.COLOR_BGR2RGB)
    target_pre = preprocess_func(target)

    akaze = cv2.AKAZE_create()
    kp_target, desc_target = akaze.detectAndCompute(target, None)
    desc_target = np.float32(desc_target)

    search_params = dict(check=50)
    index_params = dict(
        algorithm = 1, tree=5
    )

    flann = cv2.FlannBasedMatcher(index_params, search_params)

    best_matches_count = 0
    best_matches_img = None
    best_img_title = ""
    for filename in os.listdir(data_path):
        img_path = os.path.join(data_path, filename)
        scene = cv2.imread(img_path)
        scene = cv2.cvtColor(scene, cv2.COLOR_BGR2RGB)
        scene_grey = preprocess_func(scene)

        kp_scene, desc_scene = akaze.detectAndCompute(scene_grey, None)
        desc_scene = np.float32(desc_scene)

        matches = flann.knnMatch(desc_target, desc_scene, k=2)

        good = []
        for m, n in matches:
            if m.distance < 0.7 *n.distance:
                good.append([m])

        if (len(good)>best_matches_count):
            best_matches_count = len(good)
            best_matches_img = cv2.drawMatchesKnn(
                target, kp_target,
                scene, kp_scene,
                good, None,
                matchColor=[0,255,0],
                singlePointColor=[255,0,0]
            )
            best_img_title = filename

    plt.figure(figsize=(6,8))
    plt.imshow(best_matches_img)
    plt.title(best_img_title)
    plt.axis(False)
    plt.show()

best_matches_img(preprocess_v1, "Versi 1")



    