import numpy as np
import tensorflow as tf 
from tensorflow import keras 
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
# from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

iris = load_iris()
x,y = iris.data , iris.target
# Split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
# Build NN
model = tf.keras.Sequential([
    tf.keras.layers.Dense(16, activation='relu', input_shape=(4,)),
    tf.keras.layers.Dense(8, activation='relu'),
    tf.keras.layers.Dense(3, activation='linear')
])
# Compile
from tensorflow.keras.losses import SparseCategoricalCrossentropy
model.compile(
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    optimizer=tf.keras.optimizers.Adam(0.01),
    metrics = ['accuracy']
)

model.fit(
    x_train,y_train,
    epochs=200
)
# Make predictions
predictions  = model.predict(x_test)

#softmax to get probabilities
result = tf.nn.softmax(predictions)

# Evaluate
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"Test Accuracy: {test_acc:.4f}")

# Pick one test flower
single_flower = x_test[1:2]  # Shape: (1, 4)
prediction = model.predict(single_flower)
predicted_class = tf.argmax(prediction, axis=1).numpy()[0]
print(f"Predicted class for the single flower: {predicted_class}")
print(f"Actual name single flower: {iris.target_names[0]}")


#plotting decision boundary


plt.figure(figsize=(8,6))
colors = ['red', 'blue', 'green']
# for i, name in enumerate(iris.target_names):
plt.scatter(x[y==0, 2], x[y==0, 3], c='red',   label='setosa',     edgecolor='k')
plt.scatter(x[y==1, 2], x[y==1, 3], c='blue',  label='versicolor', edgecolor='k')
plt.scatter(x[y==2, 2], x[y==2, 3], c='green', label='virginica',  edgecolor='k')


plt.xlabel('Petal Length')
plt.ylabel('Petal Width')
plt.legend()
plt.title('Iris: Perfectly Separable!')
plt.show()

