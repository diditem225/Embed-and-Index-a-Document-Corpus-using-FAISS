import sys

import numpy as np

try:
    import faiss
    from sentence_transformers import SentenceTransformer
except ImportError as exc:
    print("Missing dependency:", exc.name)
    print("Install dependencies with: pip install -r requirements.txt")
    sys.exit(1)


def build_corpus():
    return [
        "Artificial Intelligence is transforming industries by automating tasks, improving decision making, and enabling predictive maintenance.",
        "FAISS enables efficient vector similarity search across large collections of embeddings.",
        "Machine learning models require high-quality data, careful training, and reliable evaluation.",
        "Python is widely used for data science tasks because it has strong libraries for analysis, visualization, and machine learning.",
        "Industrial robots use sensors and AI systems to inspect products and optimize factory workflows.",
        "Natural language processing helps companies analyze customer feedback, support tickets, and business documents.",
        "Cloud computing provides scalable infrastructure for storing data and deploying AI applications.",
        "Cybersecurity teams use anomaly detection to identify suspicious activity in network traffic.",
        "Recommendation systems personalize products, media, and services based on user behavior.",
        "Computer vision can detect defects on assembly lines and improve quality control.",
    ]


def create_search_engine():
    corpus = build_corpus()

    try:
        model = SentenceTransformer("all-MiniLM-L6-v2")
    except Exception as exc:
        print("Could not load the sentence-transformers model.")
        print("Make sure you have an internet connection for the first run,")
        print("or that 'all-MiniLM-L6-v2' is already cached locally.")
        print(f"Details: {exc}")
        sys.exit(1)

    embeddings = model.encode(corpus, convert_to_numpy=True)
    embeddings = embeddings.astype("float32")

    d = embeddings.shape[1]
    index = faiss.IndexFlatL2(d)
    index.add(embeddings)

    return model, corpus, index


def search(query, model, corpus, index, k=2):
    query_vector = model.encode([query], convert_to_numpy=True).astype("float32")

    distances, indices = index.search(query_vector, k=k)

    results = []
    for rank, idx in enumerate(indices[0], start=1):
        results.append(
            {
                "rank": rank,
                "document": corpus[idx],
                "distance": float(distances[0][rank - 1]),
            }
        )

    return results


def main():
    model, corpus, index = create_search_engine()

    query = "How can I use AI in industry?"
    results = search(query, model, corpus, index, k=2)

    print(f"Query: {query}")
    print("\nTop Results:")
    for result in results:
        print(f"{result['rank']}. {result['document']}")
        print(f"   L2 distance: {result['distance']:.4f}")


if __name__ == "__main__":
    main()
