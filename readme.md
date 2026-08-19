# Face Recognition with Minimalist Dataset

In AI, the immediate reflex when facing a computer vision problem is to deploy a deep neural network (CNN, YOLO, Transformers). But is this always the best solution, especially when dealing with a minimalist dataset?

In this project, I share the feedback and experience of creating a "homemade" facial recognition pipeline based on pure geometry, statistics, and a weighted $L_2$ distance, which achieved over 90% accuracy, outperforming a Keras CNN (just over 80% accuracy) on the exact same restricted dataset.

## Project Contents
- Image processing pipeline and masking (eyes vs. mouth)
- Centroid classification and weighted $L_2$ distance
- Comparison with a lightweight CNN model (Keras / TensorFlow)

📄 **[Read full technical details (PDF)](docREADME_EN.pdf)**

---

# Reconnaissance Faciale avec un Jeu de Données Minimaliste

En IA, le réflexe immédiat face à un problème de vision par ordinateur est de lancer un réseau de neurones profond (CNN, YOLO, Transformers). Mais est-ce toujours la meilleure solution, surtout lorsque l'on dispose d'un jeu de données minimaliste ?

Dans ce projet, je partage le retour d'expérience de la création d'un pipeline de reconnaissance faciale "fait maison" basé sur de la géométrie pure, des statistiques et une distance $L_2$ pondérée, qui a atteint plus de 90 % de précision, surpassant un CNN sous Keras (précision un peu plus de 80 %) sur le même jeu restreint de données.

## Contenu du Projet
- Pipeline de traitement d'images et masquage (yeux vs. bouche)
- Classification par centroïdes et distance $L_2$ pondérée
- Comparaison avec un modèle CNN léger (Keras / TensorFlow)

📄 **[Lire les détails techniques complets (PDF)](docREADME_FR.pdf)**
