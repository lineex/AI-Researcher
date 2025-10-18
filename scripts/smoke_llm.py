#!/usr/bin/env python3
import os
import json
from dotenv import load_dotenv, find_dotenv
from research_agent.llm_client import validate_config


def main():
    load_dotenv(find_dotenv(), override=True)
    perform = bool(os.getenv("OPENAI_API_KEY"))
    info = validate_config(perform_request=perform)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
