from flask import Flask, render_template, request
from src.chatbot import chatbot

app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def index():

    answer = ""
    sources = []
    question = ""

    if request.method == "POST":

        question = request.form.get("question", "").strip()

        if question:
            result = chatbot(question)

            answer = result["answer"]
            sources = result["sources"]

    return render_template(
        "index.html",
        question=question,
        answer=answer,
        sources=sources
    )


if __name__ == "__main__":
    app.run(debug=True)