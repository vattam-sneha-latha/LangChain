from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

load_dotenv()

# Define the model
llm = HuggingFaceEndpoint(
    repo_id="mistralai/Mistral-7B-Instruct-v0.2",
    task="text-generation"
)

model = ChatHuggingFace(llm=llm)

class Person(BaseModel):
    name: str=Field(description="The name of the person")
    age: int=Field(gt=18,description="The age of the person in years")
    city: str=Field(description="The city where the person lives")

parser = PydanticOutputParser(pydantic_object=Person)

template=PromptTemplate(
    template="Generate the name, age and city of a fictional {place} person\n {format_instructions}",
    input_variables=["place"],
    partial_variables={"format_instructions": parser.get_format_instructions()}
)
'''
prompt=template.invoke({'place':'Indian'})
'''
chain=template | model | parser

res=chain.invoke({'place':'Indian'})

print(res)