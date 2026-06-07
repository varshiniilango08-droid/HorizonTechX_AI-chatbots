import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Read FAQ file
df = pd.read_csv("faq.csv")

# Convert questions into vectors
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["Question"])

def chatbot(user_input):
    user_vec = vectorizer.transform([user_input])

    similarity = cosine_similarity(user_vec, X)

    index = similarity.argmax()

    if similarity[0][index] > 0.3:
        return df["Answer"][index]
    else:
        return "Sorry, I don't understand your question."

# Chat loop
while True:
    user = input("You: ")

    if user.lower() == "exit":
        print("Bot: Goodbye!")
        break

    print("Bot:", chatbot(user))