# Implementation-of-SVM-For-Spam-Mail-Detection

## AIM:
To write a program to implement the SVM For Spam Mail Detection.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm
1.Import the required libraries.
2.Create an email dataset with spam and non-spam labels.
3.Convert email text into numerical features using TF-IDF.
4.Train the SVM classifier using a linear kernel.
5.Predict whether the given email is spam or not spam. 


## Program:
```
/*
Program to implement the SVM For Spam Mail Detection..
Developed by: DEEPAK SUDHARSHAN B
Register Number: 212225230045
*/

# Importing required libraries
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC

# Creating email dataset
emails = [
    "Win a free iPhone now",
    "Congratulations you won a lottery",
    "Claim your free prize",
    "Get cash now",
    "Limited offer buy now",
    "Meeting is scheduled tomorrow",
    "Please submit your assignment",
    "How are you today",
    "Let's meet for lunch",
    "Your class starts at 10 AM"
]

# Email labels (1 = Spam, 0 = Not Spam)
labels = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]

# Convert text into numerical features
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(emails)

# Create SVM model
model = SVC(kernel='linear')

# Train the model
model.fit(X, labels)

# Test new emails
test_emails = [
    "Congratulations you won a free prize",
    "Please submit your assignment"
]

# Convert test emails
test_X = vectorizer.transform(test_emails)

# Predict spam or not spam
predictions = model.predict(test_X)

# Display results
print("Spam Mail Detection Results:")

for email, prediction in zip(test_emails, predictions):
    if prediction == 1:
        print(email, "-> Spam Mail")
    else:
        print(email, "-> Not Spam Mail")
```

## Output:
<img width="792" height="115" alt="image" src="https://github.com/user-attachments/assets/3078b7e3-f6e3-44ce-9151-9cef0f18f113" />



## Result:
Thus the program to implement the SVM For Spam Mail Detection is written and verified using python programming.
