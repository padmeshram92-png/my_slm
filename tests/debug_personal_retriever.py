
from inference.personal_retriever import PersonalRetriever

retriever = PersonalRetriever(
    "datasets/personal/personal.txt"
)

test_questions = [
    "what is my career goal?",
    "what is my favorite food?",
    "what is my mini n8n project?"
]

for user_question in test_questions:
    user_words = retriever.normalize(user_question)

    scored_matches = []

    for record in retriever.knowledge:
        stored_words = retriever.normalize(record["question"])

        if not stored_words:
            continue

        common_words = user_words & stored_words
        union_words = user_words | stored_words

        score = len(common_words) / len(union_words) if union_words else 0

        scored_matches.append((score, record["question"]))

    scored_matches.sort(reverse=True)

    print("\nQuestion:", user_question)
    print("Top matching records:")

    for score, question in scored_matches[:3]:
        print(f"Score: {score:.3f} | {question}")
