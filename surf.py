#pip install opencv-contrib-python==3.4.2.16
# python 3.6.8
import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt 
import os

def SURF():
    #root=os.getcwd()
    image_dir = r"C:\Users\Anil Magarde\Desktop\College\3rd year\ML\Project\train\Apple___Black_rot"
    for filename in os.listdir(image_dir):
        imgPath= os.path.join(image_dir,filename)
        image = cv.imread(imgPath)
        if image is None:
            print(f"Cannot read file: {imgPath}")
        else:
            print(f"Loaded file: {imgPath}")
    imgGray = cv.imread(imgPath,cv.IMREAD_GRAYSCALE)

    hessianThreshold=3000

    surf=cv.xfeatures2d.SURF_create(hessianThreshold)
    keypoints=surf.detect(imgGray,none)
    imgGray=cv.drawKeypoints(imgGray,keypoints,imgGray,flags=cv.DrawMatchesFlags_DRAW_RICH_KEYPOINTS)

    plt.figure()
    plt.imshow(imgGray)
    plt.show()

if __name__ == '__main__':
    SURF()


    