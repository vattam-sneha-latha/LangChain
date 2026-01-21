from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage  
import os

llm=HuggingFaceEndpoint(repo_id="mistralai/Mistral-7B-Instruct-v0.2",
                        huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN"))

model=ChatHuggingFace(llm=llm)
chat_history=[
    SystemMessage(content="You are a helpful AI assistant."),
]
while(True):
    user_input=input("You:")
    if(user_input=='exit'):
        break
    result=model.invoke(user_input)
    chat_history.append(HumanMessage(content=user_input))
    chat_history.append(AIMessage(content=result.content))
    print("AI:",result.content)

print(chat_history)