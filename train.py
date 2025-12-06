import spacy
import joblib
from sklearn.feature_extraction.text import CountVectorizer 
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
import os

# تحميل نموذج اللغة
nlp = spacy.load("en_core_web_sm")

data = []
with open("Asser\\SMSSpamCollection", "r", encoding="utf-8") as f:
    for line in f:
        label, message = line.split("\t", 1)
        doc = nlp(message)
        tokens = [token.lemma_.lower() for token in doc if not token.is_stop and not token.is_punct]
        data.append((label, " ".join(tokens)))

# تقسيم البيانات
X = [msg for lbl, msg in data]
Y = [lbl for lbl, msg in data]

# تحويل النصوص إلى أرقام
vectorizer = CountVectorizer()
X_vec = vectorizer.fit_transform(X)

# تدريب النموذج
model = MultinomialNB()
model.fit(X_vec, Y)

# تحديد مسار الحفظ داخل فولدر Asser
asser_folder = os.path.join(os.getcwd(), "Asser")
print("Current directory:", os.getcwd())
print("Saving files in:", asser_folder)

# حفظ الملفات
model_path = os.path.join(asser_folder, "model.pkl")
vectorizer_path = os.path.join(asser_folder, "vectorizer.pkl")

joblib.dump(model, model_path)
joblib.dump(vectorizer, vectorizer_path)

print("Model and vectorizer saved successfully!")
