import streamlit as st
from langchain.chains import RetrievalQA
from langchain.llms import OpenAI
from langchain.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings


DB_FAISS_PATH = 'db_faiss_CustomsManual2023'

# the func takes query and key and returns the retrieved texts
def generate_response(openai_api_key, query_text):
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        #embeddings = OpenAIEmbeddings(openai_api_key=openai_api_key)
        dbFaiss = FAISS.load_local(DB_FAISS_PATH, embeddings)
        # Create retriever interface to retrieve top 4 results of vector search
        retrieverFaiss = dbFaiss.as_retriever(search_kwargs={"k": 4})
        print("Create QA chain")
        qa = RetrievalQA.from_chain_type(llm=OpenAI(openai_api_key=openai_api_key), chain_type='stuff', retriever=retrieverFaiss)
        print(qa.run(query_text))
        return qa.run(query_text)

# Page title
st.set_page_config(page_title='🦜🔗 Ask ChatCustoms')
st.title('🦜🔗 Ask the GnosticAIChat')

# Query text
query_text = st.text_input('Enter your question:', placeholder = 'Please provide a short summary.')

# Form input and query
result = []
with st.form('myform', clear_on_submit=True):
    openai_api_key = st.text_input('OpenAI API Key', type='password', disabled=not (query_text))
    submitted = st.form_submit_button('Submit', disabled=not(query_text))
    if submitted and openai_api_key.startswith('sk-'):
        with st.spinner('Calculating...'):
            print("now generating response")
            response = generate_response(openai_api_key, query_text)
            result.append(response)
            del openai_api_key

if len(result):
    st.info(response)

