# """
# Step 1.1: import all necessary packages
# install using "pip install"
# Step 1.2: install all missing packages (tensorflow - https://www.tensorflow.org/install/pip)
# """
import tensorflow as tf #ML/AI package
import keras #ML/AI package
import matplotlib.pyplot as plt #general plots
import seaborn as sn #niche plots
import random #RNG
import numpy as np #numerical operations

"""
Step 2: Test tensorflow package in Spyder. (If a single value is returned, all
is well and we can comment out this block)
"""
print("Tensor Flow Package Test")
print("\n")
print(tf.config.list_physical_devices('CPU'))
print("\n")
normalTensor = tf.random.normal([1000, 1000])
print(normalTensor)
print("\n")
sumTensor = tf.reduce_sum(normalTensor)
print(sumTensor)
print("\n")

"""
Step 3: loading the MNIST DB and checking its properties.
The MNIST dataset contains 28x28 pixel images of hand written digits from 0-9,
more info at http://yann.lecun.com/exdb/mnist/ and 
https://www.tensorflow.org/api_docs/python/tf/keras/datasets/mnist/
"""

mnistData = keras.datasets.mnist.load_data() #load dataset
#get dimensions (this will break and you will need to check dims in the var explorer)
# print(mnistData.shape) #gives the dimension of DB

#The container is a tuple of arrays [(60k (28*28), 60k), (10k (28*28), 10k)] so
#we need to deconstruct them into separate arrays
(xTrain, yTrain), (xTest, yTest) = mnistData #deconstruct

#get individual dimensions (what are the y dimensions?)
print("MINST Data Properties")
print("\n")
print("y dimension: " +str(yTrain.shape)) 
print("x dimensions: "+ str(xTest.shape)) 
print("\n")

"""
Step 4: plot some data so we know everything is going as planned
"""
#plot one digit of each subset within the data
plt.figure("Training data")
plt.imshow(xTrain[5])
plt.title(yTrain[5]) # this is the label of the image
print("First 20 values: " + str(yTrain[0:20])) #show the first 20 values

plt.figure("Testing data")
randImg = random.randint(0,len(xTest)) #choose test image at random
plt.imshow(xTest[randImg], cmap="gray") #show the true colour mapping
plt.title(yTest[randImg])

"""
Step 5: normalise the x data
Why normalise? To have a standard representation for all images
Does it affect the network accuracy? No it doesn't'
Is there a visual 
difference between the two data? No
"""
xTest=xTest/255
xTrain=xTrain/255

#plot normed data
plt.figure("Training data normalised")
plt.imshow(xTrain[0])
plt.title(str(yTrain[0])+" normalised")
print("\n")

"""
Step 6: flatten the x data
Every pixel in the image is treated as a feature that describes the digit so
the ANN accepts a feature vector of size 28x28(x60k) (784x60k).
"""
#flatten data so that the it is a 1D array instead of 2D/3D
xTrainFlat = xTrain.reshape(len(xTrain[:,0]), len(xTrain[0])**2) #digit count, x*y pixels
xTestFlat = xTest.reshape(len(xTest[:,0]), len(xTest[0])**2)
#confirm dimensions
print("xTrain flattened dimensions: " + str(xTrainFlat.shape)) 
print("xTest flattened dimensions: " + str(xTestFlat.shape))


"""
Step 7: create and train the model
This is a shallow NN since we only specify 2 layers (input and output). Deep NNs
will have many hidden layers in between these. The number of layers will really
depend on the quality of the training data. Lots of good data will require less 
layers, but still many more than the 2 we have. One caveat of shallow networks 
is that they tend to memorise features instead of actually understanding or 
generalising. This may not be obvious with very good/clean data.

Each layer has a neuron which multiplies the input feature with a weight and adds a  
bias. Each neuron in that layer is connected to one neuron in the output layer
which accepts that neuron's value as an input, repeating the summation.
These results are summed and used as a normalised probability for that specific
output layer.
"""
#create network layers (what is activation and input shape?) (do more layers == more accuracy?)
#the comma at the shape is important
#hidden layers
model = tf.keras.Sequential([tf.keras.layers.Dense(100, input_shape=(784,), activation='relu'), #100 is the number of neurons
                              tf.keras.layers.Dense(100, activation='tanh'),
                              tf.keras.layers.Dense(100, activation='sigmoid'),
                              tf.keras.layers.Dense(10,activation='softmax')])

#summary of the model above (for single layer models this is not very useful)
model.summary()

#set the optimisation parameters (compare different optimisation methods and loss functions)
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), #standard rate
              loss='sparse_categorical_crossentropy', #useful loss func for the type of operation
              metrics=['accuracy']) #used as a benchmark, does not affect the training process

#train the network (what is epoch and how does it affect the accuracy?)
model.fit(xTrainFlat, yTrain, epochs=7)

#test with unlabelled data
result = model.evaluate(xTestFlat, yTest)

#print final values
print("_________________________________________________________________")
print('Loss = %.2f%%'% (result[0]*100)) #minimal loss func
print('Accuracy = %.2f%%'% (result[1]*100)) #maximal eff
print("_________________________________________________________________")


"""
Step 8: validate the predictions
Plot the predicted and actual data
"""
#compare the prediction with the actual data
yPredict = model.predict(xTestFlat) #predictions (probabilities)
np.set_printoptions(precision=3,suppress=True) #reduce printed precision
print(yPredict[1]*100) #scale to read as % (does not work with all activation functions)

plt.figure("Actual vs. predicted data")
plt.imshow(xTest[3], cmap="gray") #plot the actual value
plt.title("Predicted data: " + str(np.argmax(yPredict[3]))) #display the prediction

yPredictLabels = np.zeros(len(yPredict))
for i in range(len(yPredict)):
    yPredictLabels[i] = int(np.argmax(yPredict[i]))


#loop through each matrix and find the location (0-9) of the best prediction
#1. create an empty list of length of predictions
#2. loop through predictions and store each max 

#print the first actual vs predicted values

"""
Final Step: generate the confusion matrix
This matrix is used to visualise the number of correct and incorrect predictions
"""
#confusion matrix (shows the correct and incorrect predictions)
confMat = tf.math.confusion_matrix(labels=yTest, predictions=yPredictLabels)
print(confMat) #print ugly

#plot nicely using seaborn heatmap (this can be done using matplotlib but it takes more than 1 line)
plt.figure("Confusion matrix")
sn.heatmap(confMat, annot=True, fmt='d')
plt.xlabel('Predicted')
plt.ylabel('Actual')
