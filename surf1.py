import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
import os

def ORB_feature_detection():
    # Define the image directory
    image_dir = r"C:\Users\Anil Magarde\Desktop\College\3rd year\ML\Project\train\Apple___Black_rot"

    # Iterate through all files in the directory
    for filename in os.listdir(image_dir):
        imgPath = os.path.join(image_dir, filename)
        image = cv.imread(imgPath)

        if image is None:
            print(f"Cannot read file: {imgPath}")
            continue

        print(f"Processing file: {imgPath}")

        # Convert the image to grayscale
        imgGray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)

        # Initialize ORB detector
        orb = cv.ORB_create(nfeatures=1000)  # Adjust the number of features as needed

        # Detect keypoints and compute descriptors
        keypoints, descriptors = orb.detectAndCompute(imgGray, None)

        # Draw the keypoints on the image
        img_with_keypoints = cv.drawKeypoints(
            imgGray, keypoints, None, color=(0, 255, 0), flags=cv.DrawMatchesFlags_DRAW_RICH_KEYPOINTS
        )

        # Display the image with keypoints
        plt.figure()
        plt.imshow(img_with_keypoints, cmap='gray')
        plt.title(f"Keypoints in {filename}")
        plt.show()

if __name__ == '__main__':
    ORB_feature_detection()
