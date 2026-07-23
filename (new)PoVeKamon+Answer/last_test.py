import cv2
import os
import numpy as np
import matplotlib.pyplot as plt

target_path = '/Users/darrensumarlim/Desktop/Coding/ComVis/(new)PoVeKamon+Answer/Images/Object.png'
data_folder = '/Users/darrensumarlim/Desktop/Coding/ComVis/(new)PoVeKamon+Answer/Images/Data'

def preprocess_v1(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    equ = cv2.equalizeHist(gray)
    blur = cv2.medianBlur(equ, 5)
    return blur

def find_matches(preprocess_func, title):
    target = cv2.imread(target_path)
    target = cv2.cvtColor(target, cv2.COLOR_BGR2RGB)
    target_pre = preprocess_func(target)

    akaze = cv2.AKAZE_create()
    kp_target, desc_target = akaze.detectAndCompute(target_pre, None)
    desc_target = np.float32(desc_target)

    search_params = dict(check=5)
    index_params = dict(algorithm=1, tree=5)
    flann = cv2.FlannBasedMatcher(index_params, search_params)

    best_count = 0
    best_img = None
    bes_title = ""
    for filename in os.listdir(data_folder):
        img_path = os.path.join(data_folder, filename)
        scene = cv2.imread(img_path)
        scene = cv2.cvtColor(scene, cv2.COLOR_BGR2RGB)
        scene_pre = preprocess_func(scene)

        kp_scene, desc_scene = akaze.detectAndCompute(scene_pre, None)
        desc_scene = np.float32(desc_scene)

        matches = flann.knnMatch(desc_target, desc_scene, k=2)

        good = []

        for m,n in matches:
            if m.distance < 0.7 * n.distance:
                good.append([m])

        if len(good)> best_count:
            best_count = len(good)
            best_img = cv2.drawMatchesKnn(
                target, kp_target,
                scene, kp_scene,
                good, None,
                matchColor=[0,255,0],
                singlePointColor=[255,0,0]
            )
            bes_title = filename

    plt.figure(figsize=(6,8))
    plt.imshow(best_img)
    plt.title(bes_title)
    plt.axis(False)
    plt.show()


find_matches(preprocess_v1, "v1")

