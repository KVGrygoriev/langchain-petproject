from dotenv import load_dotenv
from langchain_classic import hub
from langchain_classic.agents import AgentExecutor
from langchain_classic.agents.react.agent import create_react_agent

# from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch

load_dotenv()

tools = [TavilySearch()]
# llm = ChatOllama(model="gemma3:270m", temperature=0)
llm = ChatOpenAI(model_name="gpt-4", temperature=0)
react_prompt = hub.pull("hwchase17/react")
agent = create_react_agent(llm, tools, prompt=react_prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
chain = agent_executor


# def main():
def search_react_agent():
    result = chain.invoke(
        input={
            "input": "seqrch for 3 job postings for an AI enginner usibg langchain in the Europe region in linkedin and list their details"
        },
        handle_parsing_errors=True,
    )


if __name__ == "__main__":
    search_react_agent()
