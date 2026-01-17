from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
import os
import streamlit as st
llm = HuggingFaceEndpoint(
    repo_id="mistralai/Mistral-7B-Instruct-v0.2",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN")
)

st.header("Research tool")
# static prompt
# user_input=st.text_input("Enter your query here:")

# dynamic prompt
paper_input = st.selectbox( "Select Research Paper Name", ["Attention Is All You Need", "BERT: Pre-training of Deep Bidirectional Transformers", "GPT-3: Language Models are Few-Shot Learners", "Diffusion Models Beat GANs on Image Synthesis"] )

style_input = st.selectbox( "Select Explanation Style", ["Beginner-Friendly", "Technical", "Code-Oriented", "Mathematical"] ) 

length_input = st.selectbox( "Select Explanation Length", ["Short (1-2 paragraphs)", "Medium (3-5 paragraphs)", "Long (detailed explanation)"] )
model=ChatHuggingFace(llm=llm)

''' to run this application use streamlit run prompt_ui.py'''
if st.button("summarize"):
    response=model.invoke(user_input).content
    st.text(response)
    
