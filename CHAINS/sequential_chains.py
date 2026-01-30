from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os

load_dotenv()

prompt=PromptTemplate(
    template="Generate 5 interesting facts about {topic}",
    input_variables=["topic"]
)

llm=HuggingFaceEndpoint(repo_id="mistralai/Mistral-7B-Instruct-v0.2",
                        huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN"))

model=ChatHuggingFace(llm=llm)

prompt1=PromptTemplate(
    template="Generate a detailed report on {topic}",
    input_variables=["topic"]
)

prompt2=PromptTemplate(
    template="Generate a 5 pointer summary for the following text \n {text}",
    input_variables=["text"]
)

parser=StrOutputParser
chain=prompt1 | model| parser | prompt2 | model | parser

res=chain.invoke({'topic':'black hole'})

print(res)