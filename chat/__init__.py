import logging
import os
import azure.functions as func
import requests
import json
from azure.search.documents import SearchClient
from azure.core.credentials import AzureKeyCredential
from openai import AzureOpenAI

# === CONFIGURATION ===
SEARCH_ENDPOINT = os.getenv("SEARCH_ENDPOINT")
SEARCH_API_KEY = os.getenv("SEARCH_API_KEY")
SEARCH_INDEX = os.getenv("SEARCH_INDEX")

OPENAI_ENDPOINT = os.getenv("OPENAI_ENDPOINT")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_API_VERSION = os.getenv("OPENAI_API_VERSION")
OPENAI_DEPLOYMENT = os.getenv("OPENAI_DEPLOYMENT")
print(f"SEARCH_ENDPOINT: {SEARCH_ENDPOINT}")
print(f"SEARCH_API_KEY: { SEARCH_API_KEY }")
print(f"SEARCH_INDEX: {SEARCH_INDEX}")
print(f"OPENAI_ENDPOINT: {OPENAI_ENDPOINT}")
print(f"OPENAI_API_KEY: {OPENAI_API_KEY }")
print(f"OPENAI_API_VERSION: {OPENAI_API_VERSION}")
print(f"OPENAI_DEPLOYMENT: {OPENAI_DEPLOYMENT}")
# === CLIENTS ===
search_client = SearchClient(
    endpoint=SEARCH_ENDPOINT,
    index_name=SEARCH_INDEX,
    credential=AzureKeyCredential(SEARCH_API_KEY),
)

gpt_client = AzureOpenAI(
    api_key=OPENAI_API_KEY,
    api_version=OPENAI_API_VERSION,
    azure_endpoint=OPENAI_ENDPOINT,
)

# === PROMPT TEMPLATE ===
GROUNDED_PROMPT = """
You are a friendly assistant that answers enterprise questions.
Use ONLY the sources provided below to answer in a clear, concise way.
If the sources don’t contain enough information, say "I don’t know."

Query: {query}

Sources:
{sources}
"""

def query_ai_search(query_text: str, top_k: int = 5):
    """Query Azure AI Search index and return documents."""
    results = search_client.search(search_text=query_text, top=top_k)
    return [doc.get("text") or doc.get("content") or "" for doc in results]


def ask_gpt(query: str, contexts: list[str]):
    """Ask GPT model using Azure OpenAI with grounded prompt."""
    sources = "\n".join(contexts)
    prompt = GROUNDED_PROMPT.format(query=query, sources=sources)

    response = gpt_client.chat.completions.create(
        model=OPENAI_DEPLOYMENT,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=500,
    )

    return response.choices[0].message.content


def main(req: func.HttpRequest) -> func.HttpResponse:
    print("Processing chatbot query.")
    try:
        req_body = req.get_json()
        print(f"Incoming request body: {json.dumps(req_body)}")

        user_query = req_body.get("messages", [{}])[0].get("content", "")
        if not user_query:
            raise ValueError("No user query found in request body.")

        # 1. Search enterprise data
        contexts = query_ai_search(user_query)
        print(f"Retrieved contexts: {contexts}")

        # 2. Ask GPT with grounding
        answer = ask_gpt(user_query, contexts)
        print(f"GPT answer: {answer}")

        return func.HttpResponse(
            json.dumps({"choices": [{"message": {"content": answer}}]}),
            mimetype="application/json",
        )

    except Exception as e:
        logging.exception("Error processing request")
        return func.HttpResponse(
            json.dumps({"error": str(e)}),
            status_code=500,
            mimetype="application/json",
        )
