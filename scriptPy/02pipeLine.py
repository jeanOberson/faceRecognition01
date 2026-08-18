"""
Script to process face images: convert to grayscale, apply mask and 
Hadammard product, compute Z-score normalization, generate PNG/NPY 
outputs, and calculate actor class centroids.
"""

import os
import glob
import time
import cv2
import numpy as np

# Start timing the execution process
startTime = time.time()

# List of actor categories
actorsList = [
    "AkshayKumar", 
    "AlexandraDaddario", 
    "BradPitt", 
    "CharlizeTheron", 
    "DwayneJohnson", 
    "PriyankaChopra"
]

def generateVisualPng(zScoreMatrix, outputFilePath):
    """
    Convert a Z-score matrix into a visible image (Min-Max 0-255).
    Used exclusively to generate the 96 visual PNG files.
    """
    zMin, zMax = np.min(zScoreMatrix), np.max(zScoreMatrix)
    if zMax - zMin == 0:
        normalizedImage = np.zeros(zScoreMatrix.shape, dtype=np.uint8)
    else:
        normalizedImage = (
            (zScoreMatrix - zMin) / (zMax - zMin) * 255
        ).astype(np.uint8)
    cv2.imwrite(outputFilePath, normalizedImage)

# =====================================================================
# 1. GLOBAL MASK PREPARATION
# =====================================================================
print("--- 1. MASK PREPARATION ---")
maskPngFile = "maskFace.png"
maskNpyFile = "maskFace.npy"

if not os.path.exists(maskPngFile):
    raise FileNotFoundError(f"File {maskPngFile} cannot be found!")

# Read and convert to grayscale
maskBgr = cv2.imread(maskPngFile)
maskGray = cv2.cvtColor(maskBgr, cv2.COLOR_BGR2GRAY)

# Binarization: light pixels become 1, dark pixels become 0
maskBin = (maskGray > 127).astype(np.uint8)
np.save(maskNpyFile, maskBin)
print(f"File {maskNpyFile} generated successfully (values 0 and 1).")

# =====================================================================
# 2. GRAYSCALE CONVERSION OF 90 IMAGES (*b.png -> *b.npy)
# =====================================================================
print("\n--- 2. GRAYSCALE CONVERSION ---")
# Pattern targets Train0b-4b and Test0b-9b, excluding maskFace.png
imageFilesB = glob.glob("*[0-9]b.png") 

for imageFile in imageFilesB:
    imageBgr = cv2.imread(imageFile)
    imageGray = cv2.cvtColor(imageBgr, cv2.COLOR_BGR2GRAY)
    
    baseName = imageFile.replace('.png', '')
    npyFile = f"{baseName}.npy"
    np.save(npyFile, imageGray)

print(f"{len(imageFilesB)} files *b.npy generated.")

# =====================================================================
# 3. HADAMARD & Z-SCORE (*b.npy -> *c.npy and *c.png)
# =====================================================================
print("\n--- 3. HADAMARD AND Z-SCORE ---")
# Load the newly created mask matrix
maskMatrix = np.load(maskNpyFile)

npyFilesB = glob.glob("*[0-9]b.npy")

for fileB in npyFilesB:
    imageGray = np.load(fileB)
    
    # Security check on dimensions
    if imageGray.shape != maskMatrix.shape:
        print(f"⚠️ Dimension error on {fileB} "
              f"(Image: {imageGray.shape}, Mask: {maskMatrix.shape})")
        continue

    # Hadamard product (Masking)
    isolatedImage = imageGray * maskMatrix
    floatImage = isolatedImage.astype(np.float32)
    
    # Standard Z-Score
    imageMean = np.mean(floatImage)
    imageStd = np.std(floatImage)
    
    # Division by zero security
    if imageStd == 0:
        imageStd = 1e-8
        
    zScoreImage = (floatImage - imageMean) / imageStd
    
    # Output file names
    baseName = fileB.replace('b.npy', '')
    cNpyFile = f"{baseName}c.npy"
    cPngFile = f"{baseName}c.png"
    
    # Save the 90 c files (NPY and PNG)
    np.save(cNpyFile, zScoreImage)
    generateVisualPng(zScoreImage, cPngFile)

print(f"{len(npyFilesB)} files *c.npy and *c.png generated.")

# =====================================================================
# 4. CENTROIDS CALCULATION (*TrainMc.npy and *TrainMc.png)
# =====================================================================
print("\n--- 4. CENTROIDS CALCULATION ---")

for actor in actorsList:
    # Target specifically transformed training files 'c'
    trainPattern = f"{actor}Train*c.npy"
    # Ensure exclusion of 'Mc' files if they already exist
    trainFiles = [f for f in glob.glob(trainPattern) if "TrainMc" not in f]
    
    if len(trainFiles) != 5:
        print(f"⚠️ WARNING: {len(trainFiles)} Train files "
              f"found for {actor} instead of 5.")
        continue
        
    matrixList = []
    for f in trainFiles:
        matrixList.append(np.load(f))
        
    # Compute mean across the image stack axis (pixel by pixel)
    centroidMatrix = np.mean(np.array(matrixList), axis=0)
    
    # Final centroid files
    centroidNpyFile = f"{actor}TrainMc.npy"
    centroidPngFile = f"{actor}TrainMc.png"
    
    # Save the 6 centroids (NPY and PNG)
    np.save(centroidNpyFile, centroidMatrix)
    generateVisualPng(centroidMatrix, centroidPngFile)
    print(f"Centroid saved: {centroidNpyFile} / .png")

# Compute execution duration
elapsedTime = time.time() - startTime

print("\n--- PIPELINE SUCCESSFULLY COMPLETED ---")
print(f"Total execution duration: {elapsedTime:.2f} seconds")
