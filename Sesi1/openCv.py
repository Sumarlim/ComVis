import cv2

img = cv2.imread('/Users/darrensumarlim/Desktop/Coding/ComVis/Sesi1/Wine.jpg')

# cv2.imshow('Wine', img)
# cv2.waitKey(0)
# cv2.destroyAllWindows()

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
cv2.imshow('Wine', img)
cv2.waitKey(0)
cv2.destroyAllWindows()
print(gray.shape)

