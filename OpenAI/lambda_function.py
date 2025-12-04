import os
import json
import logging
from typing import Any, Dict

from openai import OpenAI


# -------------------------------------------------------------------
# Logging setup (shows up in CloudWatch)
# -------------------------------------------------------------------
logger = logging.getLogger()
logger.setLevel(logging.INFO)

# -------------------------------------------------------------------
# OpenAI client initialization
# -------------------------------------------------------------------
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("Missing OPENAI_API_KEY environment variable")

DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

client = OpenAI(api_key=OPENAI_API_KEY)


def _ask_openai(
    messages,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.7,
) -> str:
    """
    Helper to call the OpenAI Chat Completions API and return text content.
    Raises an exception if no text content is returned.
    """
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
    )

    choice = response.choices[0].message
    content = (choice.content or "").strip()
    if not content:
        raise RuntimeError("OpenAI returned empty content")
    return content


def generate_agentic_ai_idea() -> Dict[str, Any]:
    """
    Runs the full 3-step exercise:

    1. Ask for a business area suitable for Agentic AI.
    2. Ask for a tough pain point in that area.
    3. Ask for an Agentic AI solution (as bullet points).

    Returns a dict that can be JSON-serialized.
    """

    # STEP 1: Business area
    business_prompt = (
        "Pick one specific business area that might be worth exploring "
        "for an Agentic AI opportunity. "
        "Respond with just the business area and one short sentence why."
    )
    business_messages = [
        {
            "role": "system",
            "content": "You are a pragmatic business strategist who knows where Agentic AI can help.",
        },
        {"role": "user", "content": business_prompt},
    ]
    business_area = _ask_openai(business_messages)
    logger.info(f"Chosen business area: {business_area}")

    # STEP 2: Pain point
    pain_prompt = (
        f"For this business area:\n\n{business_area}\n\n"
        "Describe one tough, high-impact pain point that might be a good "
        "target for an Agentic AI solution. Respond in 2–3 sentences."
    )
    pain_messages = [
        {
            "role": "system",
            "content": "You are excellent at uncovering painful, high-value business problems.",
        },
        {"role": "user", "content": pain_prompt},
    ]
    pain_point = _ask_openai(pain_messages)
    logger.info("Generated pain point description.")

    # STEP 3: Agentic AI solution
    solution_prompt = (
        "You are an expert in Agentic AI systems.\n\n"
        f"Business area:\n{business_area}\n\n"
        f"Pain point:\n{pain_point}\n\n"
        "Propose an Agentic AI solution in 3–6 bullet points. "
        "Explain what the agent(s) would do, what tools they might call, "
        "and how they would coordinate to solve this problem."
    )
    solution_messages = [
        {
            "role": "system",
            "content": "You design practical, implementable Agentic AI architectures.",
        },
        {"role": "user", "content": solution_prompt},
    ]
    agentic_solution = _ask_openai(solution_messages)
    logger.info("Generated Agentic AI solution.")

    return {
        "business_area": business_area,
        "pain_point": pain_point,
        "agentic_solution_markdown": agentic_solution,
    }


def lambda_handler(event, context):
    """
    AWS Lambda entrypoint.

    You can later extend this to:
      - read parameters from `event` (e.g., preferred industry, language, model)
      - choose model dynamically
      - return different shapes depending on a 'mode'
    """
    try:
        logger.info(f"Incoming event: {json.dumps(event)}")

        # Example: pick up an optional domain/industry from event
        # domain = event.get("domain")

        result = generate_agentic_ai_idea()

        return {
            "statusCode": 200,
            "body": json.dumps(result),
            "headers": {
                "Content-Type": "application/json"
            }
        }

    except Exception as e:
        logger.exception("Error in lambda_handler")
        return {
            "statusCode": 500,
            "body": json.dumps({"error": str(e)}),
            "headers": {
                "Content-Type": "application/json"
            }
        }
