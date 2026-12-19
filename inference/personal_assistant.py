
from inference.personal_retriever import PersonalRetriever


class PersonalAssistant:

    def __init__(self, personal_data_path):
        self.retriever = PersonalRetriever(personal_data_path)

    def ask(self, question):
        answer = self.retriever.retrieve(question)

        return answer


if __name__ == "__main__":

    assistant = PersonalAssistant(
        "datasets/personal/personal.txt"
    )

    print("MyPersonalSLM Personal Assistant")
    print("Type 'exit' to stop.")
    print("-" * 45)

    while True:
        question = input("\nYou: ").strip()

        if question.lower() == "exit":
            print("Assistant: Goodbye!")
            break

        if not question:
            continue

        response = assistant.ask(question)

        print("Assistant:", response)
