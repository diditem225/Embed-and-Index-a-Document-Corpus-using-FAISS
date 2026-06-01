from flask import Flask, render_template, request

from faiss_similarity_search import create_search_engine, search


app = Flask(__name__)

model, corpus, index = create_search_engine()


@app.route("/", methods=["GET", "POST"])
def home():
    query = "How can I use AI in industry?"
    results = []

    if request.method == "POST":
        query = request.form.get("query", "").strip()
        if query:
            results = search(query, model, corpus, index, k=3)
    else:
        results = search(query, model, corpus, index, k=3)

    return render_template(
        "index.html",
        corpus=corpus,
        query=query,
        results=results,
    )


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
