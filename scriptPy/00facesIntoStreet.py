"""
Script to randomly place facial images from train and test sets onto 
specific coordinates of a large street image ('rue.jpg'), applying 
random scaling (110-150%) and rotation (-12 to 12 degrees), and saving 
the results with modified filenames.
"""

import time
import random
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Start timing the execution process
startTime = time.time()

# Define dataset parameters and target coordinates
targetCoordinates = [(278, 664), (849, 550), (1190, 681), (1824, 510), (1212, 729)]
streetImagePath = "streetAlone.jpg"

# Load the base street image
streetImageOriginal = cv2.imread(streetImagePath)
if streetImageOriginal is None:
    raise FileNotFoundError(f"Could not load base image: {streetImagePath}")

# Retrieve all train and test image files (excluding rue.jpg and already modified ones)
imageFiles = [
    path for path in Path(".").glob("*.jpg")
    if path.name != "rue.jpg" and "a.jpg" not in path.name
]

processedCount = 0
transformationSummary = []

# Process each image file
for imagePath in imageFiles:
    fileName = imagePath.name
    
    # Read the face image
    faceImage = cv2.imread(str(imagePath), cv2.IMREAD_UNCHANGED)
    if faceImage is None:
        continue
        
    # Select a random coordinate from the predefined list
    chosenCenter = random.choice(targetCoordinates)
    centerX, centerY = chosenCenter
    
    # Generate random scaling factor between 1.10 (110%) and 1.50 (150%)
    scaleFactor = random.uniform(1.10, 1.50)
    
    # Generate random rotation angle between -12 and 12 degrees
    rotationAngle = random.uniform(-12.0, 12.0)
    
    # Resize the face image according to the scale factor
    originalHeight, originalWidth = faceImage.shape[:2]
    newHeight = int(originalHeight * scaleFactor)
    newWidth = int(originalWidth * scaleFactor)
    resizedFace = cv2.resize(faceImage, (newWidth, newHeight), 
                             interpolation=cv2.INTER_CUBIC)
    
    # Rotate the resized image around its center
    imageCenter = (newWidth / 2, newHeight / 2)
    rotationMatrix = cv2.getRotationMatrix2D(imageCenter, rotationAngle, 1.0)
    rotatedFace = cv2.warpAffine(resizedFace, rotationMatrix, 
                                 (newWidth, newHeight),
                                 flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REFLECT)
    
    # Work on a fresh copy of the street image for placement
    compositeCanvas = streetImageOriginal.copy()
    canvasHeight, canvasWidth = compositeCanvas.shape[:2]
    
    # Compute bounding box on the canvas centered at (centerX, centerY)
    startX = int(centerX - newWidth / 2)
    startY = int(centerY - newHeight / 2)
    endX = startX + newWidth
    endY = startY + newHeight
    
    # Handle canvas boundaries safely
    srcStartX, srcStartY = 0, 0
    srcEndX, srcEndY = newWidth, newHeight
    
    if startX < 0:
        srcStartX = -startX
        startX = 0
    if startY < 0:
        srcStartY = -startY
        startY = 0
    if endX > canvasWidth:
        srcEndX = newWidth - (endX - canvasWidth)
        endX = canvasWidth
    if endY > canvasHeight:
        srcEndY = newHeight - (endY - canvasHeight)
        endY = canvasHeight
        
    # Overlay the transformed face onto the street image canvas
    faceSlice = rotatedFace[srcStartY:srcEndY, srcStartX:srcEndX]
    canvasSlice = compositeCanvas[startY:endY, startX:endX]
    
    if faceSlice.shape[:2] == canvasSlice.shape[:2]:
        compositeCanvas[startY:endY, startX:endX] = faceSlice
        
        # Construct new filename by inserting 'a' before '.jpg'
        stemName = imagePath.stem
        outputFileName = f"{stemName}a.jpg"
        cv2.imwrite(outputFileName, compositeCanvas)
        
        processedCount += 1
        transformationSummary.append({
            "name": outputFileName,
            "scale": scaleFactor,
            "angle": rotationAngle,
            "coord": chosenCenter
        })

# Compute execution duration
elapsedTime = time.time() - startTime

# Display final processing summary
print("=== PROCESSING SUMMARY ===")
print(f"Total images processed successfully: {processedCount}")
print(f"Total execution duration: {elapsedTime:.2f} seconds")
print("Sample transformations applied:")
for record in transformationSummary[:5]:
    print(f" - {record['name']} -> Pos: {record['coord']}, "
          f"Scale: {record['scale']:.2f}, Angle: {record['angle']:.2f}°")

# Generate and display a matplotlib diagnostic chart
scaleValues = [item["scale"] for item in transformationSummary]
angleValues = [item["angle"] for item in transformationSummary]

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.hist(scaleValues, bins=10, color='skyblue', edgecolor='black')
plt.title("Distribution of Scale Factors")
plt.xlabel("Scale Ratio")
plt.ylabel("Frequency")

plt.subplot(1, 2, 2)
plt.hist(angleValues, bins=10, color='salmon', edgecolor='black')
plt.title("Distribution of Rotation Angles")
plt.xlabel("Angle (Degrees)")
plt.ylabel("Frequency")

plt.tight_layout()
plt.show()
