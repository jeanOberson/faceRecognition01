"""
Script to train and evaluate a lightweight CNN using Keras
on 30 train images and 60 test images, including execution timing.
"""

import time
import glob
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

import tensorflow as tf
from tensorflow.keras import layers, models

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

actorToIdx = {actor: i for i, actor in enumerate(actorsList)}

# Standard size for CNN input
IMG_SIZE = 128

print("Loading and preparing dataset...")

def loadDataset(pattern):
    filePaths = glob.glob(pattern)
    imagesList = []
    labelsList = []
    
    for filePath in filePaths:
        # Find which actor owns the file
        labelIdx = -1
        for actor in actorsList:
            if actor in filePath:
                labelIdx = actorToIdx[actor]
                break
        
        # Read in grayscale
        img = cv2.imread(filePath, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        
        # Normalize [0, 1] and add channel dimension (128, 128, 1)
        img = img.astype(np.float32) / 255.0
        img = np.expand_dims(img, axis=-1)
        
        imagesList.append(img)
        labelsList.append(labelIdx)
        
    return np.array(imagesList), np.array(labelsList)

# 1. Load Train (30) and Test (60) datasets[cite: 2]
xTrain, yTrain = loadDataset("*Train*[0-9]b.png")
xTest, yTest = loadDataset("*Test*[0-9]b.png")

print(f"Loaded train images shape: {xTrain.shape}")
print(f"Loaded test images shape: {xTest.shape}")

# =====================================================================
# 2. LIGHTWEIGHT CNN ARCHITECTURE (Keras - Conv2D)[cite: 2]
# =====================================================================
model = models.Sequential([
    layers.Input(shape=(IMG_SIZE, IMG_SIZE, 1)),
    
    layers.Conv2D(16, (3, 3), padding='same', activation='relu'),
    layers.MaxPooling2D((2, 2)), # 64x64[cite: 2]
    
    layers.Conv2D(32, (3, 3), padding='same', activation='relu'),
    layers.MaxPooling2D((2, 2)), # 32x32[cite: 2]
    
    layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
    layers.MaxPooling2D((2, 2)), # 16x16[cite: 2]
    
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    
    # Prevent heavy overfitting on 30 images[cite: 2]
    layers.Dropout(0.4), 
    
    # Softmax for multi-class classification[cite: 2]
    layers.Dense(len(actorsList), activation='softmax') 
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# =====================================================================
# 3. CNN TRAINING
# =====================================================================
epochsCount = 25
print(f"\n--- CNN TRAINING ON {epochsCount} EPOCHS ---")
history = model.fit(xTrain, yTrain, epochs=epochsCount, 
                    batch_size=5, verbose=1)

# =====================================================================
# 4. EVALUATION AND PERFORMANCE REPORT
# =====================================================================
print("\n--- CNN EVALUATION ON 60 TESTS ---")
yPredProbs = model.predict(xTest)
yPred = np.argmax(yPredProbs, axis=1)

yTrueNames = [actorsList[i] for i in yTest]
yPredNames = [actorsList[i] for i in yPred]

# Compute execution duration
elapsedTime = time.time() - startTime
print(f"\nTotal execution duration: {elapsedTime:.2f} seconds")

print("\n=========================================================")
print("                 PERFORMANCE REPORT (Keras CNN)          ")
print("=========================================================")
print(classification_report(yTrueNames, yPredNames, 
                            target_names=actorsList))

# Generate Confusion Matrix (Oranges Palette for CNN)[cite: 2]
confMatrix = confusion_matrix(yTrueNames, yPredNames, labels=actorsList)
plt.figure(figsize=(10, 8))
sns.heatmap(confMatrix, annot=True, fmt='d', cmap='Oranges', 
            xticklabels=actorsList, yticklabels=actorsList,
            linewidths=1, linecolor='black')
plt.title("Confusion Matrix (Keras CNN - Direct Training)", pad=20)
plt.ylabel("True Actor")
plt.xlabel("Predicted Actor")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig("Matrice_Confusion_CNN_Keras.png", dpi=300)
plt.show()


