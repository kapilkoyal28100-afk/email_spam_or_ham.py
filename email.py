import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


df = pd.read_csv("emails.csv")

# print("Columns:", df.columns.tolist())
# print("\nFirst 5 rows:")
# print(df.head())






df["spam"] = pd.to_numeric(df["spam"], errors="coerce")

df = df.dropna(subset=["spam"])

X = df["text"]
y = df["spam"]


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


vectorizer = TfidfVectorizer(
    stop_words="english")

X_train_vect = vectorizer.fit_transform(X_train)
X_test_vect = vectorizer.transform(X_test)


model = LogisticRegression()

model.fit(X_train_vect, y_train)


y_pred = model.predict(X_test_vect)


print("\n----- MODEL EVALUATION -----")

print("Accuracy:", accuracy_score(y_test, y_pred))

print("Precision:", precision_score(y_test, y_pred, zero_division=0))

print("Recall:", recall_score(y_test, y_pred, zero_division=0))

print("F1 Score:", f1_score(y_test, y_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

email = [
    "Your account has been selected for a special cash reward. Claim your money today!",
    "Hi, can you send me the meeting schedule for tomorrow?",
    "You have been chosen as our lucky winner. Click here to receive your prize.",
    "The project presentation has been moved to Friday afternoon.",
    "Get an instant loan of ₹10 lakh with no paperwork. Apply now!",
    "Hey, I am running late. Please wait for me near the college gate.",
    "Your credit card is eligible for a 90% cashback offer. Activate now!",
    "Please review the database schema before our next meeting.",
    "Congratulations! You have won a brand-new smartphone in our promotional draw.",
    "Can you share yesterday's lecture notes with me?",
    "Earn ₹50,000 every month from home. No experience required. Register immediately!",
    "Your order has been dispatched and will arrive within three working days."]


email_vect = vectorizer.transform(email)

prediction = model.predict(email_vect)

for i , j in zip(email, prediction):
    if j == 1 :
        print("spam ")
    else:
        print("ham")
