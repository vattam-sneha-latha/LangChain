from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
import os
import streamlit as st
from langchain_core.prompts import PromptTemplate,load_prompt
# to run this application use streamlit run prompt_ui.py
llm = HuggingFaceEndpoint(
    repo_id="mistralai/Mistral-7B-Instruct-v0.2",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN")
)

st.header("Research tool")
# static prompt
# user_input=st.text_input("Enter your query here:")

paper_input = st.selectbox( "Select Research Paper Name", ["Attention Is All You Need", "BERT: Pre-training of Deep Bidirectional Transformers", "GPT-3: Language Models are Few-Shot Learners", "Diffusion Models Beat GANs on Image Synthesis"] )

style_input = st.selectbox( "Select Explanation Style", ["Beginner-Friendly", "Technical", "Code-Oriented", "Mathematical"] ) 

length_input = st.selectbox( "Select Explanation Length", ["Short (1-2 paragraphs)", "Medium (3-5 paragraphs)", "Long (detailed explanation)"] )
model=ChatHuggingFace(llm=llm)

# dynamic prompt
# we use PromptTemplate especially for dynamic prompts and in plcae of input_variables we can use the user inputs
# input_variables are the dynamic values that will change every time your prompt is used.

# They are the blanks in your prompt that LangChain must fill before sending it to the LLM.
# so the values which we mention in input_variables should only be used with that names in prompt template
# validate template is used to check if the input variables are correctly used in the template or not and the matching of input_varibales with the template
# th no.of input_variables should be equal to the no.of dynamic values used in the template and the and the names should also match
# we can replace the below code and the above drop downs paper_input, style_input,length_input into a seperate file and load in into this file using load_prompt function
# I am placing the below prompt template inside prompt_generator.py
'''
template=PromptTemplate(template= Summarize the research paper "{paper_input}" in a {style_input} style with a {length_input} length. Provide key insights and contributions of the paper.,
                        input_variables=["paper_input", "style_input", "length_input"],validate_template=True)

prompt=template.invoke({
    "paper_input":paper_input,
    "style_input":style_input,
    "length_input":length_input
})
'''
template=load_prompt("template.json")

# here we are using invoke two times to invoke template and one invoke for model.invoke
# so instead we prepare a chain using LLMChain class which takes llm and prompt as input and then we can call the chain with the dynamic values directly
'''

prompt=template.invoke({
    "paper_input":paper_input,
    "style_input":style_input,
    "length_input":length_input

})
'''

if st.button("summarize"):
    chain=template | model
    response=chain.invoke({
        "paper_input":paper_input,
        "style_input":style_input,
        "length_input":length_input
    })
    st.text(response)
    
