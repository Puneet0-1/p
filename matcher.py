import pandas as pd
from embedder import Embedder
from search import Matcher

# Load dataset
try:
    df = pd.read_csv('leetcode_simplified.csv')
    descriptions = df['description'].tolist()
except FileNotFoundError:
    print("Error: Could not find 'leetcode_simplified.csv'. Please ensure the file exists.")
    exit(1)

# Embed all problems
embedder = Embedder()
embeddings = embedder.encode(descriptions)

# Build matcher
matcher = Matcher(embeddings)

def find_similar_problems(new_problem_text):
    query_embedding = embedder.encode([new_problem_text])[0]
    indices, distances = matcher.match(query_embedding)
    results = df.iloc[indices]
    return results[['id', 'title', 'tags', 'difficulty']].to_dict(orient='records')


if __name__ == "__main__":
    user_query = input("Enter your problem description: ")
    matches = find_similar_problems(user_query)
    print("\nTop matches:")
    for match in matches:
        print(f"- {match['title']} ({match['difficulty']}) | Tags: {match['tags']}")
