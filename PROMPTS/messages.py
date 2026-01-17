from langchain.messages import HumanMessage, AIMessage, SystemMessage

from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
import os

llm=HuggingFaceEndpoint(repo_id="mistralai/Mistral-7B-Instruct-v0.2",
                        huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN"))

model=ChatHuggingFace(llm=llm)

messages=[
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content="Explain the theory of relativity in simple terms."),
]

result=model.invoke(messages)
messages.append(result.content)
print(messages)