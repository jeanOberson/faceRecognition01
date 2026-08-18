"""
Batch aligns face images (*a.jpg) using 68 landmarks, normalizes to 100x100,
and saves outputs as *b.png. Displays execution time, logs, and a plot grid.
"""

import os
import glob
import time
import cv2
import dlib
import numpy as np
import matplotlib.pyplot as plt

# Start execution timer
startTime = time.time()

# -------------------------------------------------------------------------
# Configuration parameters
# -------------------------------------------------------------------------
outputSize = (100, 100)                     # Target size (width, height)
desiredLeftEye = (0.23, 0.35)               # Target left eye ratio
predictorPath = "shape_predictor_68_face_landmarks.dat"

# Search for all matching JPG files in current directory ending with 'a.jpg'
inputFiles = sorted(glob.glob("*a.jpg"))

if not inputFiles:
    print("No matching *a.jpg files found in the current directory.")
    exit()

# -------------------------------------------------------------------------
# Face & Landmark Detector Setup (Classic HOG + Shape Predictor)
# -------------------------------------------------------------------------
print(f"--> Found {len(inputFiles)} file(s) to process.")
print("--> Loading dlib HOG detector and shape predictor...")
faceDetector = dlib.get_frontal_face_detector()
landmarkPredictor = dlib.shape_predictor(predictorPath)

processedResults = []
processedCount = 0
failedCount = 0

# -------------------------------------------------------------------------
# Batch Processing Loop
# -------------------------------------------------------------------------
for inputPath in inputFiles:
    outputPath = inputPath[:-5] + "b.png"
    image = cv2.imread(inputPath)
    
    if image is None:
        print(f"Warning: Could not read image {inputPath}. Skipping.")
        failedCount += 1
        continue

    imgHeight, imgWidth = image.shape[:2]
    grayImage = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 1. Standard detection attempt (Fast & Precise)
    detectedFaces = faceDetector(grayImage, 2)

    # 2. Option A: Fallback using histogram equalization for contrast enhancement (if 1st fails)
    if len(detectedFaces) == 0:
        eqGray = cv2.equalizeHist(grayImage)
        detectedFaces = faceDetector(eqGray, 2)

    # 3. Option B: Fallback using higher upsampling (upsample = 3) as a last resort
    if len(detectedFaces) == 0:
        detectedFaces = faceDetector(grayImage, 3)

    if len(detectedFaces) == 0:
        print(f"Warning: No face detected in {inputPath}. Skipping.")
        failedCount += 1
        continue
        
    # 1. Standard detection attempt (Fast & Precise)
    detectedFaces = faceDetector(grayImage, 2)

    # 2. Option A: Fallback using histogram equalization for contrast enhancement (if 1st fails)
    if len(detectedFaces) == 0:
        eqGray = cv2.equalizeHist(grayImage)
        detectedFaces = faceDetector(eqGray, 2)

    # 3. Option B: Fallback using higher upsampling (upsample = 3) as a last resort
    if len(detectedFaces) == 0:
        detectedFaces = faceDetector(grayImage, 3)

    # Select primary face rectangle
    faceRect = max(detectedFaces, key=lambda r: r.width() * r.height())
    shape = landmarkPredictor(grayImage, faceRect)
    landmarks = np.array([[p.x, p.y] for p in shape.parts()])

    # Calculate eye centers
    leftEyeCenter = landmarks[36:42].mean(axis=0).astype("int")
    rightEyeCenter = landmarks[42:48].mean(axis=0).astype("int")

    # Affine transformation alignment geometry
    deltaX = rightEyeCenter[0] - leftEyeCenter[0]
    deltaY = rightEyeCenter[1] - leftEyeCenter[1]
    angle = np.degrees(np.arctan2(deltaY, deltaX))

    desiredRightEyeX = 1.0 - desiredLeftEye[0]
    desiredDistX = (desiredRightEyeX - desiredLeftEye[0]) * outputSize[0]
    actualDist = np.sqrt((deltaX ** 2) + (deltaY ** 2))
    scale = desiredDistX / actualDist if actualDist > 0 else 1.0

    eyesCenter = (
        float((leftEyeCenter[0] + rightEyeCenter[0]) / 2),
        float((leftEyeCenter[1] + rightEyeCenter[1]) / 2)
    )

    rotMatrix = cv2.getRotationMatrix2D(eyesCenter, angle, scale)
    tX = outputSize[0] * 0.5
    tY = outputSize[1] * desiredLeftEye[1]
    rotMatrix[0, 2] += (tX - eyesCenter[0])
    rotMatrix[1, 2] += (tY - eyesCenter[1])

    alignedFace = cv2.warpAffine(
        image, rotMatrix, outputSize, flags=cv2.INTER_CUBIC
    )

    # Save processed face as *b.png
    cv2.imwrite(outputPath, alignedFace)
    processedCount += 1

    processedResults.append({
        'file': inputPath,
        'out': outputPath,
        'angle': angle,
        'scale': scale,
        'alignedFace': cv2.cvtColor(alignedFace, cv2.COLOR_BGR2RGB)
    })

# Calculate total execution duration
executionTime = time.time() - startTime

# -------------------------------------------------------------------------
# Execution Summary and Result Display
# -------------------------------------------------------------------------
print("\n" + "=" * 50)
print("             BATCH PROCESSING SUMMARY")
print("=" * 50)
print(f"Total files detected    : {len(inputFiles)}")
print(f"Successfully processed  : {processedCount}")
print(f"Failed / Skipped        : {failedCount}")
print(f"Output size             : {outputSize[0]}x{outputSize[1]} px")
print(f"Total processing time   : {executionTime:.4f} seconds")
print("=" * 50)

# Display grid sample of output results (up to 12 images)
if processedResults:
    sampleSize = min(12, len(processedResults))
    cols = 4
    rows = (sampleSize + cols - 1) // cols
    plt.figure(figsize=(12, 3 * rows))
    
    for idx in range(sampleSize):
        item = processedResults[idx]
        plt.subplot(rows, cols, idx + 1)
        plt.imshow(item['alignedFace'])
        plt.title(f"{item['out']}\n{item['angle']:.1f}° | s:{item['scale']:.2f}",
                  fontsize=8)
        plt.axis("off")
        
    plt.suptitle("Batch Processing Output Sample (*b.png)", fontsize=12)
    plt.tight_layout()
    plt.show()
