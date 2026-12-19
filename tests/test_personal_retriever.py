
from inference.personal_retriever import PersonalRetriever

retriever = PersonalRetriever(
    "datasets/personal/personal.txt"
)

test_questions = [
    "what is my full name?",
    "which college am i studying at?",
    "what am i studying?",
    "where am i from?",
    "what are my technical skills?",
    "what is my career goal?",
    "what is my crop prediction project?",
    "what is my mini n8n project?",
    "what are my hobbies?",
    "what is my favorite food?"
]

print("PERSONAL RETRIEVAL TEST")
print("=" * 50)

for question in test_questions:
    answer = retriever.retrieve(question)

    print("\nQuestion:", question)
    print("Answer:", answer)
    print("-" * 50)
