import os
import json
from dotenv import load_dotenv
from groq import Groq
from app.knowledge_base import search

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def analyze_symptoms(symptoms: str, age: int = None, gender: str = None) -> dict:
    results = search(symptoms, top_k=3)
    
    kb_text = ""
    for i, r in enumerate(results, 1):
        kb_text += f"""
{i}. Disease: {r['disease']}
   Symptoms: {r['symptoms']}
   Urgency: {r['urgency']}
   Specialist: {r['specialist']}
   Precautions: {r['precautions']}
   Description: {r['description']}
"""

    context = f"Patient symptoms: {symptoms}"
    if age:
        context += f", Age: {age}"
    if gender:
        context += f", Gender: {gender}"

    prompt = f"""You are MediAgent, an AI medical assistant.

{context}

Based on the medical knowledge base search results below, analyse the symptoms and respond.

KNOWLEDGE BASE RESULTS:
{kb_text}

Provide your response in this exact format:

**Most Likely Condition:** [condition name]

**Confidence:** [High/Medium/Low]

**Urgency Level:** [Critical/High/Moderate/Low]

**Recommended Specialist:** [specialist name]

**What to do now:** [2-3 clear action steps]

**Precautions:** [key precautions]

**Disclaimer:** This is AI-generated information only. Always consult a real doctor for medical advice.
"""

    try:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=800,
        )
        analysis = response.choices[0].message.content

        return {
            "success": True,
            "symptoms": symptoms,
            "analysis": analysis,
            "steps": [],
        }
    except Exception as e:
        return {
            "success": False,
            "symptoms": symptoms,
            "analysis": f"Analysis failed: {str(e)}",
            "steps": [],
        }