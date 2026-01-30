from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os
from langchain_core.runnables import RunnableParallel

load_dotenv()

prompt=PromptTemplate(
    template="Generate 5 interesting facts about {topic}",
    input_variables=["topic"]
)

llm=HuggingFaceEndpoint(repo_id="mistralai/Mistral-7B-Instruct-v0.2",
                        huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN"))

text='''
Here’s a concise yet engaging overview of **Artificial Intelligence (AI):**

---

## 🤖 What is AI?
Artificial Intelligence refers to computer systems designed to perform tasks that normally require human intelligence. These tasks include learning, reasoning, problem-solving, perception, and language understanding.

---

## 🌟 Key Areas of AI
- **Machine Learning (ML):** Algorithms that learn patterns from data and improve over time.
- **Natural Language Processing (NLP):** Enables machines to understand and generate human language.
- **Computer Vision:** Allows systems to interpret and analyze visual information like images and videos.
- **Robotics:** Combines AI with mechanical systems to create autonomous machines.
- **Expert Systems:** Rule-based systems that mimic human decision-making.

---

## ⚡ Applications of AI
- **Healthcare:** Diagnosing diseases, drug discovery, personalized treatment.
- **Finance:** Fraud detection, algorithmic trading, customer service chatbots.
- **Transportation:** Self-driving cars, traffic optimization.
- **Education:** Personalized learning, intelligent tutoring systems.
- **Daily Life:** Voice assistants, recommendation systems (Netflix, YouTube, Amazon).

---

## 🌍 Why AI Matters
AI is transforming industries by:
- Increasing efficiency and productivity.
- Unlocking new scientific discoveries.
- Enhancing personalization in services.
- Raising important ethical questions about privacy, bias, and job displacement.

---

## ✨ Example Thought
AI is often described as the “electricity of the 21st century”—a foundational technology that powers innovation across nearly every field.

---

'''

parser=StrOutputParser()


model1=ChatHuggingFace(llm=llm)
# generate notes for the text
prompt1=PromptTemplate(
    template="Generate simple and short notes for the following text \n {text}",  
    input_variables=["text"]
)


model2=ChatHuggingFace(llm=llm)
# generates quiz for the text simultaneously independent of the notes from above
prompt2=PromptTemplate(
    template="Generate a quiz with answers for the following text \n {text}",
    input_variables=["text"]
)


parallel_chain=RunnableParallel({
    'notes':prompt1 | model1 | parser,
    'quiz':prompt2 | model2 | parser
})


model_combined=ChatHuggingFace(llm=llm)
prompt_combined=PromptTemplate(
    template="Given the following notes and quiz, generate a comprehensive summary \n Notes: {notes} \n Quiz: {quiz}",
    input_variables=["notes","quiz"]
)

chain_combined=prompt_combined | model_combined | parser

final_chain=parallel_chain | chain_combined

final_res=final_chain.invoke({'text':text})

print(final_res)