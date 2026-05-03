"""
Module 6 Week B — Core Skills Drill: Embedding Basics"""

import numpy as np


def load_glove(filepath):
    """Load pre-trained GloVe vectors from a text file."""
    glove_dict = {}
    with open(filepath,'r', encoding='utf-8') as f :
        for line in f :
            parts = line.strip().split()

            word = parts[0]
            vector = np.array(parts[1:],dtype=np.float32)

            if vector.shape[0]== 50:
                glove_dict[word]=vector
             

    return glove_dict                


def cosine_similarity(vec1, vec2):
    """Compute cosine similarity between two vectors"""
    dot_product = np.dot(vec1,vec2)

    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    if norm1==0 or norm2==0:
        return 0.0
    
    similarity = dot_product/(norm1 * norm2)

    return float(similarity)


def nearest_neighbors(word, embeddings, n=5):
    """Find the n most similar words to the given word"""
    if word not in embeddings:
        return []
    query_vec = embeddings[word]
    similarities = []
    for other_word,other_vec in embeddings.items():
        if other_word == word:
           continue

        sim = cosine_similarity(query_vec,other_vec)
        similarities.append((other_word,sim))

    similarities.sort(key=lambda x:x[1],reverse =True)

    return similarities[:n]

if __name__ == "__main__":
    glove = load_glove("data/glove_50k_50d.txt")
    if glove:
        print(f"Loaded {len(glove)} word vectors")

        # Task 2: Word similarity
        sim = cosine_similarity(glove.get("king", np.zeros(50)),
                                glove.get("queen", np.zeros(50)))
        if sim is not None:
            print(f"cosine('king', 'queen') = {sim:.4f}")

        sim2 = cosine_similarity(glove.get("king", np.zeros(50)),
                                 glove.get("banana", np.zeros(50)))
        if sim2 is not None:
            print(f"cosine('king', 'banana') = {sim2:.4f}")

        # Task 3: Nearest neighbors
        neighbors = nearest_neighbors("king", glove, n=5)
        if neighbors:
            print(f"Nearest to 'king': {neighbors}")
