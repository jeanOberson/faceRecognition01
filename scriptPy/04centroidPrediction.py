"""
Script for prediction with Weighted Double Mask (Eyes vs Mouth).
Neutralizes the impact of smiles (teeth) on L2 distance, 
including execution timing.
"""

import time
import glob
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

# Start timing the execution process
startTime = time.time()

actorsList = [
    "AkshayKumar", 
    "AlexandraDaddario", 
    "BradPitt", 
    "CharlizeTheron", 
    "DwayneJohnson", 
    "PriyankaChopra"
]

# =====================================================================
# 1. LOADING AND AUTOMATIC SPLITTING OF GLOBAL MASK
# =====================================================================
maskFace = np.load("maskFace.npy")

# Find vertical limits of the face to split correctly
yIndices = np.where(np.any(maskFace == 1, axis=1))[0]
yMin, yMax = yIndices[0], yIndices[-1]
faceHeight = yMax - yMin

# Splitting threshold: 65% top for eyes/nose, 35% bottom for mouth
splitY = yMin + int(faceHeight * 0.65)

# Creation of eyes/nose mask (upper part)
maskEyes = maskFace.copy()
maskEyes[splitY:, :] = 0

# Creation of mouth mask (lower part)
maskMouth = maskFace.copy()
maskMouth[:splitY, :] = 0

# WEIGHTS (Adjustable: reduce mouth weight if it causes issues)
WEIGHT_EYES = 0.7
WEIGHT_MOUTH = 0.3

print("--- LOADING AND PREPARING CENTROIDS ---")
centroidsEyes = {}
centroidsMouth = {}

for actor in actorsList:
    centroidMatrix = np.load(f"{actor}TrainMc.npy")
    # Isolate corresponding zones in the centroid
    centroidsEyes[actor] = centroidMatrix * maskEyes
    centroidsMouth[actor] = centroidMatrix * maskMouth

# Initialize evaluation lists
yTrue = []
yPred = []

print("\n--- EVALUATING TEST FILES (WEIGHTED L2) ---")
testFiles = glob.glob("*Test*c.npy")

for filePath in testFiles:
    trueActor = filePath.split("Test")[0]
    yTrue.append(trueActor)
    
    testMatrix = np.load(filePath)
    
    # Valid masks (pixels > 0 and belonging to the zone)
    validEyes = (maskEyes == 1) & (testMatrix > 0)
    validMouth = (maskMouth == 1) & (testMatrix > 0)
    
    distances = {}
    for actorCandidate in actorsList:
        # 1. L2 distance on eyes / nose
        tEyes = testMatrix[validEyes]
        cEyes = centroidsEyes[actorCandidate][validEyes]
        distEyes = np.sqrt(np.sum(np.square(tEyes - cEyes))) \
            if len(tEyes) > 0 else 0
        
        # 2. L2 distance on mouth
        tMouth = testMatrix[validMouth]
        cMouth = centroidsMouth[actorCandidate][validMouth]
        distMouth = np.sqrt(np.sum(np.square(tMouth - cMouth))) \
            if len(tMouth) > 0 else 0
        
        # 3. Weighted combination of both distances
        totalDistance = (WEIGHT_EYES * distEyes) + \
                        (WEIGHT_MOUTH * distMouth)
        distances[actorCandidate] = totalDistance
        
    # Prediction is the actor that minimizes this combined distance
    predictedActor = min(distances, key=distances.get)
    yPred.append(predictedActor)

print(f"{len(testFiles)} files evaluated successfully.")

# Compute execution duration
elapsedTime = time.time() - startTime
print(f"\nTotal execution duration: {elapsedTime:.2f} seconds")

# =====================================================================
# RESULTS AND WEIGHTED CONFUSION MATRIX
# =====================================================================
print("\n=========================================================")
print(f"      PERFORMANCE REPORT (Eyes: {WEIGHT_EYES}, Mouth: {WEIGHT_MOUTH})")
print("=========================================================")
print(classification_report(yTrue, yPred, target_names=actorsList))

confMatrix = confusion_matrix(yTrue, yPred, labels=actorsList)

plt.figure(figsize=(10, 8))
sns.heatmap(confMatrix, annot=True, fmt='d', cmap='Purples', 
            xticklabels=actorsList, yticklabels=actorsList,
            linewidths=1, linecolor='black')
plt.title(f"Confusion Matrix (Weighted L2 | Eyes: {WEIGHT_EYES}, "
          f"Mouth: {WEIGHT_MOUTH})", pad=20)
plt.ylabel("True Actor")
plt.xlabel("Predicted Actor")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig("Matrice_Confusion_Ponderee.png", dpi=300)
plt.show()


