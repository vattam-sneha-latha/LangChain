from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
import os
from langchain_core.prompts import ChatPromptTemplate
# to run this application use streamlit run prompt_ui.py
llm = HuggingFaceEndpoint(
    repo_id="mistralai/Mistral-7B-Instruct-v0.2",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN")
)

model=ChatHuggingFace(llm=llm)
'''
if you use the below method langchain acts in a faulty way
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
chat_template=ChatPromptTemplate([
    SystemMessage(content="You are a helpful {domain} expert"),
    HumanMessage(content="Explain in simple terms what is {topic} ?")
])
'''

chat_template=ChatPromptTemplate([
    ('system', "You are a helpful {domain} expert"),
    ('human', "Explain in simple terms what is {topic} ?")
])

prompt=chat_template.invoke({'domain':'cricket','topic':'Dusra'})

print(" Final Prompt: ",prompt)

print(model.invoke(prompt))