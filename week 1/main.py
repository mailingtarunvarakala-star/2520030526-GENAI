print("Program started successfully!")

import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("ERROR: Gemini API key not found in .env")
else:
    try:
        print("Connecting to Google Gemini...")

        client = genai.Client(api_key=api_key)

        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents="What is Artificial Intelligence? Explain in simple words."
        )

        print("\n========== LLM RESPONSE ==========")
        print(response.text)
        print("==================================")

    except Exception as e:
        print("ERROR:", e)