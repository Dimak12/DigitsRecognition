# 🧠 Handwritten Digit Recognition (ANN)

An Artificial Neural Network (ANN) built with **TensorFlow/Keras** to recognize handwritten digits (0–9).  
The project has two parts:  
1. Training and testing on the **MNIST dataset** (60,000 training images, 10,000 test images).  
2. Testing the trained model on **custom handwritten digits** created by us.  

---

## 🚀 Project Overview
- Implemented a **4-layer ANN** with ReLU, Tanh, Sigmoid, and Softmax activations.  
- Preprocessed and normalized 28×28 grayscale digit images.  
- Flattened images into 784-feature vectors for ANN input.  
- Achieved **~97.6% accuracy** on the MNIST test set.  
- Evaluated the same model on **custom handwritten digits**, achieving **~60% accuracy**.  

This project demonstrates both the **strengths of ANNs on clean datasets** and the **challenges of real-world generalization**.

---

## 📊 Results

### MNIST Dataset
- Training Accuracy: ~99%  
- Test Accuracy: **97.6%**  
- Confusion Matrix shows strong diagonal dominance (high accuracy across all digits).  

### Custom Handwritten Digits
- Test Accuracy: **60%**  
- Lower accuracy due to **domain shift** (real handwriting vs. MNIST).  
- Highlights the importance of **data augmentation** and **more diverse training data**.  

---

## 🖼️ Results Images

| MNIST Samples | MNIST Confusion Matrix |
|---------------|-------------------------|
|<img width="1000" height="500" alt="mnist-samples" src="https://github.com/user-attachments/assets/db167f8d-20f7-4b34-9191-11e850b6bc64" /> | <img width="800" height="600" alt="mnist-confusion" src="https://github.com/user-attachments/assets/6e5de05c-e1d4-419c-9f97-aeff56d8bb0a" /> |

| Custom Samples | Custom Confusion Matrix |
|----------------|--------------------------|
| <img width="1000" height="500" alt="custom-samples" src="https://github.com/user-attachments/assets/849f9b6c-a621-4a38-bb96-817cc59a90a9" /> | <img width="800" height="600" alt="custom-confusion" src="https://github.com/user-attachments/assets/5d26edc7-818a-4b59-9e92-b6d807b63a74" /> |

| Training vs Validation Accuracy |
|------------------------------|
| <img width="640" height="480" alt="training-accuracy" src="https://github.com/user-attachments/assets/fc830659-1315-4a00-9488-3215ccb21084" />| 

## 🛠️ Tech Stack
- **Python**
- **TensorFlow / Keras**
- **NumPy**
- **Matplotlib**
- **Seaborn**
- **PIL (Pillow)**

---

