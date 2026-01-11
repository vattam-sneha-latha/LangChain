import os
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

# Load environment variables
load_dotenv()

HF_API_KEY = os.getenv("HUGGINGFACEHUB_API_KEY")

# Initialize Hugging Face client
client = InferenceClient(
    model="allura-forge/Llama-3.3-8B-Instruct",
    token=HF_API_KEY
)

# Prompt
prompt = "Explain Generative AI in very simple terms."

# Generate response
response = client.text_generation(
    prompt,
    max_new_tokens=150,
    temperature=0.7
)
print(response)