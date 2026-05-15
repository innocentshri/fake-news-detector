import streamlit as st
import pickle

@st.cache_resource
def load_components():
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

model, vectorizer = load_components()

st.title("📰 Fake News Detector")
st.write("Paste a news article or headline below to verify its authenticity.")

user_input = st.text_area("Enter News Text:", height=200)

if st.button("Analyze Text"):
    if user_input.strip():
        vectorized_input = vectorizer.transform([user_input])
        
        prediction = model.predict(vectorized_input)[0]
        probabilities = model.predict_proba(vectorized_input)[0]
        
        confidence = max(probabilities) * 100
        
        st.subheader("Result:")
        if prediction == 'REAL':
            st.success(f"✅ **REAL NEWS** (Confidence: {confidence:.2f}%)")
        else:
            st.error(f"🚨 **FAKE NEWS** (Confidence: {confidence:.2f}%)")
    else:
        st.warning("Please enter some text first!")
