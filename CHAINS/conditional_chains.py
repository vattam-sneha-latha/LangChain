from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import os
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from pydantic import BaseModel, Field
from typing import Literal
from langchain_core.runnables import RunnableParallel, RunnableBranch, RunnableLambda

load_dotenv()

llm=HuggingFaceEndpoint(repo_id="mistralai/Mistral-7B-Instruct-v0.2",
                        huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN"))

model=ChatHuggingFace(llm=llm)

parser=StrOutputParser()

# we created a pydantic class because we dont know that the first model after analyzation may give the sentiment in different forms, it may give a sentence or it may just give positive or negative
class Feedback(BaseModel):

    sentiment: Literal['positive', 'negative'] = Field(description='Give the sentiment of the feedback')

parser2=PydanticOutputParser(pydantic_object=Feedback)

prompt1=PromptTemplate(
    template="Classift the sentiment of the following feedback into positive or negative \n {feedback} \n {format_instructions}",
    input_variables=["feedback"],
    partial_variables={"format_instructions": parser2.get_format_instructions()}
)

classifier_chain = prompt1 | model1 | parser2

# if the response is positive
prompt2 = PromptTemplate(
    template='Write an appropriate response to this positive feedback \n {feedback}',
    input_variables=['feedback']
)

# if the response is negative
prompt3 = PromptTemplate(
    template='Write an appropriate response to this negative feedback \n {feedback}',
    input_variables=['feedback']
)
'''
branch_chain=RunnableBranch(
    (condition1,chain1),
    (condition2,chain2),
    default chain
)
'''
branch_chain=RunnableBranch(
    (lambda x:x.sentiment=='positive', prompt2 | model | parser),
    (lambda x:x.sentiment=='negative', prompt3 | model | parser),
    RunnableLambda(lambda x: "could not find sentiment") # not a chain
)

print(classifier_chain.invoke({'feedback':'The product is really awesome'}))
