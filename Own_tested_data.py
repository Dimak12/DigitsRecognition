# -*- coding: utf-8 -*-
"""
Created on Mon May  6 22:53:29 2024

@author: Plandi
"""

import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import seaborn as sn
import random
import numpy as np
from PIL import Image
import os

# Load your own images
folder_path = r'C:\Users\dipla\Documents\DEECE\BET\2024\AIN\Practical\Digs'
own_images = []
own_labels = []

for filename in os.listdir(folder_path):
    # Assuming the label is the first part of the filename before an underscore or dot
    label = int(filename.split('_')[0]) if '_' in filename else int(filename.split('.')[0])
    
    # Load and preprocess the image
    image_path = os.path.join(folder_path, filename)
    img = Image.open(image_path).convert('L')  # Convert to grayscale
    img = img.resize((28, 28), resample=Image.Resampling.LANCZOS)  # Resize to match MNIST
    img_array = np.array(img)
    img_array = img_array / 255.0  # Normalize to [0, 1]
    
    own_images.append(img_array)
    own_labels.append(label)

own_images = np.array(own_images)
own_labels = np.array(own_labels)
x_own_flat = own_images.reshape(len(own_images), 28*28)

# Plot a random image from your dataset with its label
plt.figure("Own Testing data")
randImg = random.randint(0, len(own_images))
plt.imshow(own_images[randImg], cmap="gray")
plt.title(f"Label: {own_labels[randImg]}")
plt.show()

# Load the MNIST dataset
mnistData = keras.datasets.mnist.load_data()
(xTrain, yTrain), (xTest, yTest) = mnistData

# Normalize and flatten the data
xTrain = xTrain / 255.0
xTest = xTest / 255.0
xTrainFlat = xTrain.reshape(len(xTrain), 28 * 28)
xTestFlat = xTest.reshape(len(xTest), 28 * 28)

# Create and train the model
model = tf.keras.Sequential([tf.keras.layers.Dense(100, input_shape=(784,), activation='relu'), #100 is the number of neurons
                              tf.keras.layers.Dense(100, activation='tanh'),
                              tf.keras.layers.Dense(100, activation='sigmoid'),
                              tf.keras.layers.Dense(10,activation='softmax')
])
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), #standard rate
              loss='sparse_categorical_crossentropy', #useful loss func for the type of operation
              metrics=['accuracy']) #used as a benchmark, does not affect the training process

#train the network (what is epoch and how does it affect the accuracy?)
model.fit(xTrainFlat, yTrain, epochs=7)

# Test with your own data
result = model.evaluate(x_own_flat, own_labels)
#print final values
print("_________________________________________________________________")
print('Loss = %.2f%%'% (result[0]*100)) #minimal loss func
print('Accuracy = %.2f%%'% (result[1]*100)) #maximal eff
print("_________________________________________________________________")

# Predict class probabilities and labels
yPredict = model.predict(x_own_flat)
np.set_printoptions(precision=3, suppress=True)
print(yPredict[1] * 100)  # Scale to read as percentages

yPredictLabels = np.argmax(yPredict, axis=1)

plt.figure("Actual vs. Predicted Data")
plt.imshow(own_images[1], cmap='gray')
plt.title(f"Predicted: {yPredictLabels[1]}, Actual: {own_labels[1]}")
plt.show()

# Generate the confusion matrix
confMat = tf.math.confusion_matrix(labels=own_labels, predictions=yPredictLabels)
print(confMat)

# Plot the confusion matrix
plt.figure("Confusion Matrix")
sn.heatmap(confMat, annot=True, fmt='d')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()