import cv2
import os 
import numpy as np

train_dir = '/Users/darrensumarlim/Desktop/Coding/ComVis/uap/images/train'
train_folder = os.listdir(train_dir)

test_dir = "/Users/darrensumarlim/Desktop/Coding/ComVis/uap/images/test"
test_folder = os.listdir(test_dir)

face_cascade = cv2.CascadeClassifier("uap/haarcascade_frontalface_default.xml")
face_recognizer = cv2.face.LBPHFaceRecognizer_create()

#training
face_list = []
class_list = []

def train():
    for i, person_name in enumerate(train_folder):
        image_path = train_dir + '/' + person_name
        for image in os.listdir(image_path):
            full_img_path = image_path + '/' + image
            
            if '.db' in full_img_path:
                continue

            img_gray = cv2.imread(full_img_path, cv2.IMREAD_GRAYSCALE)

            detected_face = face_cascade.detectMultiScale(img_gray, scaleFactor=1.2, minNeighbors=5)

            if len(detected_face) < 1:
                continue

            for rect in detected_face:
                x, y, w, h = rect
                face_img = img_gray[y:y+h, x:x+w]

                face_list.append(face_img)
                class_list.append(i)

    face_recognizer.train(face_list, np.array(class_list))

def test():
    total_prediction = 0
    correct_prediction = 0
    for person_name in test_folder:
        image_path = test_dir + '/' + person_name
        for image in os.listdir(image_path):
            full_img_path = image_path + '/' + image
            print(full_img_path)
            if '.db' in full_img_path:
                continue

            img_bgr = cv2.imread(full_img_path)
            img_gry = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

            detected_face = face_cascade.detectMultiScale(img_gry, scaleFactor=1.2, minNeighbors=5)

            if len(detected_face) < 1:
                continue

            total_prediction +=1

            for rect in detected_face:
                x, y, w, h = rect
                face_img = img_gry[y:y+h, x:x+w]
                res, confidence = face_recognizer.predict(face_img)

                predicted_name = train_folder[res]
                if predicted_name == person_name:
                    correct_prediction += 1
                    boxColor = (0,255,0)
                else:
                    boxColor = (0,0,255)

                cv2.rectangle(img_bgr, (x,y), (x+w, y+h), boxColor, 2)
                text = f"{predicted_name}: {confidence:.2f}%"
                cv2.putText(img_bgr, text, (x,y-10), 1, 1, boxColor, 2)
                cv2.imshow('result', img_bgr)
                cv2.waitKey(0)
    return total_prediction, correct_prediction

def predict(img_bgr):
    img_gry = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    detected_face = face_cascade.detectMultiScale(img_gry, scaleFactor=1.2, minNeighbors=5)

    if len(detected_face) < 1:
        return

    for rect in detected_face:
        x, y, w, h = rect
        face_img = img_gry[y:y+h, x:x+w]
        res, confidence = face_recognizer.predict(face_img)

        predicted_name = train_folder[res]

        cv2.rectangle(img_bgr, (x,y), (x+w, y+h), (255, 0,0 ), 2)
        text = f"{predicted_name}: {confidence:.2f}%"
        cv2.putText(img_bgr, text, (x,y-10), 1, 1, (255, 0, 0), 2)
        cv2.imshow('result', img_bgr)
        cv2.waitKey(0)

while(True):
    print("1. Testing")
    print("2. Prdict")
    print("3. Exit")

    choice = input(">> ")
    if choice == "1":
        train()
        total_prediction, correct_prediction = test()
        print(f'Average Accuracy: {correct_prediction/total_prediction}')
    elif choice == '2':
        img_bgr = cv2.imread("/Users/darrensumarlim/Desktop/Coding/ComVis/uap/images/test/mark/1.jpg")
        predict(img_bgr)
    elif choice == '3':
        break


