from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os

load_dotenv()

# temperature value ranges from 0 to 2
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

result = llm.invoke("What is the capital of India?")
print(result.content)
