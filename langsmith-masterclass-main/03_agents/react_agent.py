
import os
import requests

from pathlib import Path
from dotenv import load_dotenv

# ==========================================
# 1. LOAD ENVIRONMENT VARIABLES
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"

load_dotenv(dotenv_path=ENV_PATH, override=True)

# LangSmith configuration
os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_PROJECT"] = "Agent"

LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
WEATHERSTACK_API_KEY = os.getenv("WEATHERSTACK_API_KEY")

print("\n========== CONFIGURATION ==========")
print("ENV FILE FOUND:", ENV_PATH.exists())
print("LangSmith API Key:", bool(LANGSMITH_API_KEY))
print("Weatherstack API Key:", bool(WEATHERSTACK_API_KEY))
print("Tracing Enabled:", os.getenv("LANGSMITH_TRACING"))
print("Project Name:", os.getenv("LANGSMITH_PROJECT"))
print("===================================\n")

if not LANGSMITH_API_KEY:
    raise ValueError("LANGSMITH_API_KEY missing in .env file")

if not WEATHERSTACK_API_KEY:
    raise ValueError("WEATHERSTACK_API_KEY missing in .env file")


# ==========================================
# 2. IMPORT LANGCHAIN COMPONENTS
# ==========================================

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
from langchain.agents import create_react_agent, AgentExecutor
from langsmith import Client


# ==========================================
# 3. INITIALIZE DUCKDUCKGO SEARCH TOOL
# ==========================================

search_tool = DuckDuckGoSearchRun()


# ==========================================
# 4. WEATHERSTACK API TOOL
# ==========================================

@tool
def get_weather_data(city: str) -> str:
    """
    Fetches current weather information for a given city.
    """

    url = "https://api.weatherstack.com/current"

    params = {
        "access_key": WEATHERSTACK_API_KEY,
        "query": city
    }

    try:
        response = requests.get(
            url,
            params=params,
            timeout=20
        )

        response.raise_for_status()

        data = response.json()

        if "error" in data:
            return f"Weatherstack API Error: {data['error']}"

        location = data.get("location", {})
        current = data.get("current", {})

        result = {
            "city": location.get("name"),
            "country": location.get("country"),
            "temperature": current.get("temperature"),
            "feels_like": current.get("feelslike"),
            "humidity": current.get("humidity"),
            "weather_description": current.get("weather_descriptions"),
            "wind_speed": current.get("wind_speed"),
            "observation_time": current.get("observation_time")
        }

        return str(result)

    except requests.RequestException as e:
        return f"Weather request failed: {str(e)}"

    except ValueError:
        return "Error: Invalid JSON response from Weatherstack."


# ==========================================
# 5. INITIALIZE OLLAMA LLM
# ==========================================

llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0
)


# ==========================================
# 6. CONNECT TO LANGSMITH
# ==========================================

client = Client(
    api_key=LANGSMITH_API_KEY
)

print("Connected to LangSmith configuration.")


# ==========================================
# 7. PULL REACT PROMPT FROM LANGSMITH HUB
# ==========================================

prompt = client.pull_prompt(
    "hwchase17/react",
    dangerously_pull_public_prompt=True
)

print("ReAct prompt loaded successfully.")


# ==========================================
# 8. CREATE REACT AGENT
# ==========================================

tools = [
    search_tool,
    get_weather_data
]

agent = create_react_agent(
    llm=llm,
    tools=tools,
    prompt=prompt
)


# ==========================================
# 9. CREATE AGENT EXECUTOR
# ==========================================

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    max_iterations=5,
    handle_parsing_errors=True
)


# ==========================================
# 10. RUN THE AGENT
# ==========================================

print("\n========== RUNNING REACT AGENT ==========\n")

try:

    response = agent_executor.invoke(
        {
            "input": "What is the current temperature of Swat?"
        },
        config={
            "run_name": "Weather ReAct Agent",
            "tags": ["ReAct", "Ollama", "Weather"],
            "metadata": {
                "project": "Agent"
            }
        }
    )

    print("\n========== AGENT RESPONSE ==========\n")

    print(response["output"])

    print("\n====================================")

    print("\nCheck LangSmith Dashboard:")
    print("https://smith.langchain.com/")

except Exception as e:

    print("\nAGENT EXECUTION ERROR:")
    print(str(e))
