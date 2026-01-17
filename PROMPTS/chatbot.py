from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
import os

llm=HuggingFaceEndpoint(repo_id="mistralai/Mistral-7B-Instruct-v0.2",
                        huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN"))

model=ChatHuggingFace(llm=llm)
chat_history=[]
while(True):
    user_input=input("You:")
    if(user_input=='exit'):
        break
    result=model.invoke(user_input)
    chat_history.append((user_input,result.content))
    print("AI:",result.content)