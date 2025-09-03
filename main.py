from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langgraph.prebuilt import create_react_agent
from dotenv import load_dotenv

load_dotenv()

@tool
def calculate(x: float, y: float) -> str:
    """Calculates basic math."""
    return f'The result of {x} + {y} is {x + y}.'


def main():
    model = ChatOpenAI(temperature=0)

    tools = [calculate]
    agent_executor = create_react_agent(model, tools)

    print('Welcome! I am your AI assistant. Type "quit" to exit.')
    print("You can ask me to perform calculations or chat with me.")

    while True:
        user_input = input("\nYou: ").strip()

        if user_input == "quit":
            break

        print("\nAI: ", end="")
        for chunk in agent_executor.stream(
            {"messages": [HumanMessage(content=user_input)]}
        ):
            if "agent" in chunk and "messages" in chunk["agent"]:
                for message in chunk["agent"]["messages"]:
                    print(message.content, end="")
        print()

if __name__ == "__main__":
    main()
