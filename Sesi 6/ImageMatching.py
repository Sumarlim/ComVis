import cv2
import matplotlib.pyplot as plt

img_object = cv2.imread("/Users/darrensumarlim/Desktop/Coding/ComVis/Sesi 6/box.png")
img_scene = cv2.imread("/Users/darrensumarlim/Desktop/Coding/ComVis/Sesi 6/box_in_frame.png")

#Convert color to RGB
img_object = cv2.cvtColor(img_object, cv2.COLOR_BGR2RGB)
img_scene = cv2.cvtColor(img_scene, cv2.COLOR_BGR2RGB)

# Blat  object untuk algorithm
sift = cv2.SIFT_create()
kp_obj, desc_obj = sift.detectAndCompute(img_object, None)
kp_scene, desc_scene = sift.detectAndCompute(img_scene, None)

# Siapin algorithm flann
FLANN_INDEX_KDTREE = 1
search_params = dict(check = 50)
index_params = dict(
    algorithm=FLANN_INDEX_KDTREE,
    tree=5
)

# algoritm flann
flann = cv2.FlannBasedMatcher(index_params, search_params)
matches = flann.knnMatch(desc_obj, desc_scene, k=2)

# kasih validasi/filter
matches_mask = []
for _ in range(len(matches)):
    matches_mask.append([0,0])

for i, (m,n) in enumerate(matches):
    if m.distance < 0.7 * n.distance:
        matches_mask[i] = [1,0]

#gambar hasilnya 
img_result = cv2.drawMatchesKnn(
    img_object, kp_obj,
    img_scene, kp_scene,
    matches, None,
    matchColor=[0,255,0],
    singlePointColor=[0,255,0],
    matchesMask=matches_mask
)

plt.imshow(img_result)
plt.show()