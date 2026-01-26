from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
import os
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
load_dotenv()

llm=HuggingFaceEndpoint(repo_id="mistralai/Mistral-7B-Instruct-v0.2",
                        task="text-generation")

model=ChatHuggingFace(llm=llm)


# 1st prompt detailed report
template1=PromptTemplate(
    template="Write a detailed report on {topic}",
    input_variables=["topic"])
# 2nd prompt summary
template2=PromptTemplate(
    template="Write a 5 line summary on following text {text}",
    input_variables=["text"])

parser = StrOutputParser()

# flow is template1 -> model gives result (detailed explanation )-> parser (explanation ) -> template2 (we send the explanation to summarize)-> model give result (summary)-> parser (parses)
chain=template1 | model | parser | template2 | model | parser

result=chain.invoke({"topic":"Artificial Intelligence"})

# gives summary of detailed report on Artificial Intelligence
print(result) 