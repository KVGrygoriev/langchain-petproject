from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from schemas import AgentResponse

load_dotenv()

tools = [TavilySearch()]
llm = ChatOpenAI(model_name="gpt-4", temperature=0)

agent = create_agent(llm, tools, response_format=AgentResponse)


def search_react_agent():
    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "search for 3 job postings for an AI engineer using langchain in the Europe region in linkedin and list their details",
                }
            ]
        }
    )
    print(result["structured_response"])


if __name__ == "__main__":
    search_react_agent()
