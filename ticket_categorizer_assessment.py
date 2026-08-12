import pandas as pd
import re

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix



data = {
    "subject": [
        "Payment failed", "Double charged", "Refund issue",
        "Credit card charged", "Invoice problem", "Payment pending",
        "Unable to login", "Website error", "Application crashing",
        "Password reset error", "Server problem", "Technical issue",
        "Software not working", "System error", "Login problem",

        "Leave request", "Salary question", "HR policy",
        "Annual leave", "Employee benefits", "Joining documents",
        "Attendance issue", "Holiday policy", "Interview question",
        "Payroll question",

        "Office timing", "Contact information", "General question",
        "Product information", "Working hours", "Company location",
        "Service information", "Customer support", "Business inquiry",
        "Feedback"
    ],

    "body": [
        "My payment failed while making a purchase",
        "I was charged twice for the same order",
        "I have not received my refund yet",
        "My credit card was charged incorrectly",
        "Please help me with my invoice",
        "My payment has been pending for a long time",
        "I cannot login to my account",
        "The website shows an error",
        "The application keeps crashing",
        "I cannot reset my password",
        "The server is not responding",
        "I am facing a technical problem",
        "The software is not working properly",
        "The system is showing an error",
        "I have a problem logging into the system",

        "I want to apply for annual leave",
        "I have a question about my salary",
        "Please explain the HR policy",
        "How many leave days do I have",
        "What employee benefits are available",
        "Which documents are required for joining",
        "There is an issue with my attendance",
        "Please tell me about holiday policy",
        "I have a question about the interview process",
        "I have a question about my payroll",

        "What are your office working hours",
        "How can I contact your company",
        "I have a general question",
        "Please provide product information",
        "What time does customer support open",
        "Where is your company located",
        "I need information about your services",
        "How can I contact customer support",
        "I have a business inquiry",
        "I would like to provide feedback"
    ],

    "category": [
        "Billing", "Billing", "Billing", "Billing", "Billing", "Billing",
        "Technical", "Technical", "Technical", "Technical", "Technical",
        "Technical", "Technical", "Technical", "Technical",
        "HR", "HR", "HR", "HR", "HR", "HR", "HR", "HR", "HR", "HR",
        "General", "General", "General", "General", "General",
        "General", "General", "General", "General", "General"
    ]
}

df = pd.DataFrame(data)

print("Dataset created successfully!")
print("\nDataset shape:", df.shape)
print("\nCategory distribution:")
print(df["category"].value_counts())



df["text"] = df["subject"] + " " + df["body"]



def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


df["clean_text"] = df["text"].apply(clean_text)


X = df["clean_text"]
y = df["category"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)



vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2)
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("\nTF-IDF features:", X_train_tfidf.shape)



model = MultinomialNB()

model.fit(X_train_tfidf, y_train)

print("\nModel training completed!")



y_pred = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, y_pred)

print("\n==============================")
print("MODEL EVALUATION")
print("==============================")

print("Accuracy:", round(accuracy, 3))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


new_tickets = [
    "I was charged twice for my order",
    "My account is showing a login error",
    "How can I apply for annual leave",
    "What are your customer support working hours",
    "I have not received my refund"
]

clean_new_tickets = [
    clean_text(ticket)
    for ticket in new_tickets
]

new_tfidf = vectorizer.transform(clean_new_tickets)

predictions = model.predict(new_tfidf)

probabilities = model.predict_proba(new_tfidf)

confidence = probabilities.max(axis=1)


threshold = 0.50

print("\n==============================")
print("NEW TICKET PREDICTIONS")
print("==============================")

for ticket, prediction, conf in zip(
    new_tickets,
    predictions,
    confidence
):

    if conf < threshold:
        final_category = "Manual Review"
    else:
        final_category = prediction

    print("\nTicket:", ticket)
    print("Predicted Category:", final_category)
    print("Confidence:", round(conf, 3))