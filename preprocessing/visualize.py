import matplotlib.pyplot as plt
import cv2

def show(original, processed):
    plt.figure(figsize=(10,5))

    plt.subplot(1,2,1)
    plt.title("Original")
    plt.imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    plt.axis("off")

    plt.subplot(1,2,2)
    plt.title("Processed")
    plt.imshow(processed)
    plt.axis("off")

    plt.show()
