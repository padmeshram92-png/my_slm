
from pathlib import Path
import re


class PersonalRetriever:

    def __init__(self, data_path):
        self.data_path = Path(data_path)
        self.knowledge = self.load_knowledge()

    def load_knowledge(self):
        text = self.data_path.read_text(encoding="utf-8")
        records = []

        for block in text.split("\n\n"):
            lines = block.strip().splitlines()

            if len(lines) == 2:
                question = lines[0].replace(
                    "question ", "", 1
                ).strip().lower()

                answer = lines[1].replace(
                    "answer ", "", 1
                ).strip()

                records.append({
                    "question": question,
                    "answer": answer
                })

        return records

    def normalize(self, text):
        text = text.lower().strip()

        contractions = {
            "what's": "what is",
            "whats": "what is",
            "who's": "who is",
            "whos": "who is",
            "where's": "where is",
            "wheres": "where is",
            "i'm": "i am",
            "you're": "you are",
            "don't": "do not",
            "dont": "do not"
        }

        for old, new in contractions.items():
            text = text.replace(old, new)

        # Equivalent question patterns
        text = re.sub(r"\bwho am i\b", "my name", text)
        text = re.sub(r"\bwhat am i called\b", "my name", text)
        text = re.sub(
            r"\bwhat do people call me\b", "my name", text
        )

        text = re.sub(r"[^a-z0-9\s]", "", text)

        stopwords = {
            "what", "is", "my", "the", "a", "an",
            "am", "i", "me", "do", "does", "did",
            "was", "were", "are", "you", "your",
            "how", "when", "where", "which", "who",
            "and", "of", "to", "in", "at", "for",
            "not"
        }

        synonyms = {
            "goal": "career",
            "target": "career",
            "profession": "career",
            "job": "career",
            "occupation": "career",
            "hobby": "interest",
            "hobbies": "interest",
            
              # Name variations
            "tell": "name",
            "called": "name",
            "named": "name" 
        }
        # Remove conversational filler words
        filler_words = {
            "can", "could", "please", "tell",
            "me", "about", "give", "say",
            "know", "want", "would"
        }

        text = " ".join(
           word for word in text.split()
           if word not in filler_words
        )
        words = text.split()

        normalized_words = {
            synonyms.get(word, word)
            for word in words
            if word not in stopwords
        }

        return normalized_words

    def retrieve(self, user_question):
        user_words = self.normalize(user_question)
        scored_matches = []

        for record in self.knowledge:
            stored_words = self.normalize(record["question"])

            if not stored_words:
                continue

            common_words = user_words & stored_words
            union_words = user_words | stored_words

            score = (
                len(common_words) / len(union_words)
                if union_words else 0
            )

            scored_matches.append((score, record))

        scored_matches.sort(
            key=lambda item: item[0],
            reverse=True
        )

        unknown = (
            "I don't have that information in my personal knowledge base."
        )

        if not scored_matches:
            return unknown

        best_score, best_match = scored_matches[0]

        if best_score < 0.35:
            return unknown

        if len(scored_matches) > 1:
            second_score = scored_matches[1][0]

            if best_score - second_score < 0.10:
                return unknown

        return best_match["answer"]
