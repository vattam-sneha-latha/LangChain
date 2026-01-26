'''
The purpose of this code is the person provides a review on profuct and the model summarizes and identifies whether sentiment of that review
'''

from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from typing import TypedDict
import os

load_dotenv()

llm=HuggingFaceEndpoint(repo_id="mistralai/Mistral-7B-Instruct-v0.2",
                        huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN"),
                        temperature=0)

model=ChatHuggingFace(llm=llm)

# schema

class Review(TypedDict):

    summary: str
    sentiment: str
structured_model=model.with_structured_output(Review)

# instaed of invoking model we invoke structured_model
res=model.invoke("""
You are an information extraction system.

RULES:
- Output ONLY valid JSON
- No explanation
- No markdown
- No trailing text

Schema:
{
  "summary": string,
  "sentiment": "positive | negative | neutral"
}

Review:
I recently upgraded to the Samsung Galaxy S24 Ultra, and I must say, it’s an absolute powerhouse! The Snapdragon 8 Gen 3 processor makes everything lightning fast—whether I’m gaming, multitasking, or editing photos. The 5000mAh battery easily lasts a full day even with heavy use, and the 45W fast charging is a lifesaver.

The S-Pen integration is a great touch for note-taking and quick sketches, though I don't use it often. What really blew me away is the 200MP camera—the night mode is stunning, capturing crisp, vibrant images even in low light. Zooming up to 100x actually works well for distant objects, but anything beyond 30x loses quality.

However, the weight and size make it a bit uncomfortable for one-handed use. Also, Samsung’s One UI still comes with bloatware—why do I need five different Samsung apps for things Google already provides? The $1,300 price tag is also a hard pill to swallow.

Pros:
Insanely powerful processor (great for gaming and productivity)
Stunning 200MP camera with incredible zoom capabilities
Long battery life with fast charging
S-Pen support is unique and useful
                                 
Review by sneha
""")

print(res)
print(type(res))  # <class 'dict'>  
print(res['summary'])
print(res['sentiment'])