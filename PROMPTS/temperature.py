'''
Docstring for PROMPTS.tempearture
Temperature in LLM calling is a setting that controls how random or creative the model’s responses are.
'''

from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
import os

llm = HuggingFaceEndpoint(
    repo_id="mistralai/Mistral-7B-Instruct-v0.2",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN")
)


# if we keep temperature=0 no matter how many we run the code we get the same output
chat = ChatHuggingFace(llm=llm,temperature=0.7)

print(chat.invoke("What is the capital of India?").content)

