"""
MailPilot - First AI Email Assistant (Day 1)
Demonstrates a basic LLM API integration using the Groq API and the OpenAI Python SDK.
"""

import os
from dotenv import load_dotenv
from openai import APIConnectionError, APIError, AuthenticationError, OpenAI, RateLimitError

# Groq's OpenAI-compatible API endpoint and configurable model name
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "openai/gpt-oss-20b"

# Sample email provided for Day 1 testing
SAMPLE_EMAIL = """Subject: Meeting Schedule for Project Discussion

Hello,

We need to discuss the progress of our AI project. Please let me know whether you are available for a meeting tomorrow at 10 AM.

Regards,
Project Coordinator"""


def get_groq_client() -> OpenAI | None:
    """Load the API key from environment variables and initialize the OpenAI client for Groq."""
    # Load variables from a local .env file if one exists
    load_dotenv()

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key or not api_key.strip():
        print("Error: GROQ_API_KEY is missing.")
        print("Please set GROQ_API_KEY in a local .env file or as an environment variable.")
        return None

    # Initialize the OpenAI SDK pointing to Groq's OpenAI-compatible base URL
    return OpenAI(
        api_key=api_key.strip(),
        base_url=GROQ_BASE_URL,
    )


def analyze_email(client: OpenAI, email_text: str, model_name: str) -> str | None:
    """Send an email and instruction to the LLM and return the AI-generated explanation."""
    # Guard against empty input before making an API request
    if not email_text or not email_text.strip():
        print("Error: Email input is empty. Please provide an email to analyze.")
        return None

    system_instruction = (
        "You are MailPilot, a helpful AI email assistant. "
        "Read the given email and provide a short, clear explanation of: "
        "1) What the sender is communicating, and "
        "2) What action the recipient may need to take."
    )

    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": email_text},
            ],
            temperature=0.3,
        )
        return response.choices[0].message.content

    except AuthenticationError:
        print("Error: Authentication failed. Please check that your GROQ_API_KEY is valid.")
    except RateLimitError:
        print("Error: Rate limit exceeded. Please wait a moment and try again.")
    except APIConnectionError:
        print("Error: Unable to connect to the Groq API. Please check your internet connection.")
    except APIError as err:
        print(f"Error: Groq API returned an error: {err}")
    except Exception as err:
        print(f"Error: An unexpected error occurred: {err}")

    return None


def main() -> None:
    """Run MailPilot Day 1: send the sample email to the LLM and display the response."""
    print("=== MailPilot - First AI Email Assistant (Day 1) ===\n")

    client = get_groq_client()
    if client is None:
        return

    # Allow overriding the model via GROQ_MODEL while defaulting to openai/gpt-oss-20b
    model_name = os.getenv("GROQ_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL

    print("Input Email:")
    print("-" * 50)
    print(SAMPLE_EMAIL)
    print("-" * 50)
    print(f"\nSending request to Groq (model: {model_name})...\n")

    ai_response = analyze_email(client, SAMPLE_EMAIL, model_name)

    if ai_response:
        print("AI Assistant Response:")
        print("-" * 50)
        print(ai_response)
        print("-" * 50)


if __name__ == "__main__":
    main()
