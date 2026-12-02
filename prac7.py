# Step 1: Import the library
from sklearn.naive_bayes import BernoulliNB

# Step 2: Create the training dataset
# Symptoms: Fever, Cough, Fatigue
# 1 = Yes, 0 = No

X = [
    [1, 1, 1],
    [1, 1, 0],
    [1, 0, 1],
    [0, 1, 0],
    [0, 1, 1],
    [0, 0, 0]
]

# Diagnosis labels
y = [
    'Flu',
    'Flu',
    'Flu',
    'Cold',
    'Cold',
    'Cold'
]

# Step 3: Create and train the Naive Bayes model
model = BernoulliNB()
model.fit(X, y)

# Step 4: Predict diagnosis for a new patient
patient = [[1, 1, 1]]

prediction = model.predict(patient)

print("Predicted diagnosis:", prediction[0])

# Step 5: Perform probabilistic inference
probabilities = model.predict_proba(patient)

for diagnosis, probability in zip(model.classes_, probabilities[0]):
    print(diagnosis, "=", round(probability, 2))

# Step 6: Try one more patient
patient2 = [[0, 1, 0]]

prediction2 = model.predict(patient2)

print("Predicted diagnosis:", prediction2[0])
