import nltk
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from faq_data import faqs

nltk.download('punkt')
nltk.download('stopwords')

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Text preprocessing function
def preprocess(text):
    text = text.lower()
    tokens = word_tokenize(text)

    tokens = [word for word in tokens if word not in string.punctuation]
    tokens = [word for word in tokens if word not in stopwords.words('english')]

    return " ".join(tokens)
# Prepare FAQ questions
questions = list(faqs.keys())
processed_questions = [preprocess(q) for q in questions]

# Vectorize questions
vectorizer = TfidfVectorizer()
faq_vectors = vectorizer.fit_transform(processed_questions)

# Chatbot response function
def chatbot_response(user_input):
    user_input = preprocess(user_input)
    user_vector = vectorizer.transform([user_input])

    similarity = cosine_similarity(user_vector, faq_vectors)
    index = similarity.argmax()

    if similarity[0][index] > 0.2:
        return faqs[questions[index]]
    else:
        return "Sorry, I couldn't understand your question."

# Chat loop
print("🤖 FAQ Chatbot (type 'exit' to quit)")
while True:
    user_query = input("You: ")
    if user_query.lower() == "exit":
        print("Chatbot: Thank you! Have a nice day 😊")
        break
    print("Chatbot:", chatbot_response(user_query))
