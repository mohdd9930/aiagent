from flask import Flask, request, jsonify
from transformers import pipeline

app = Flask(__name__)

# Load the DistilBERT model for question-answering
qa_pipeline = pipeline("question-answering", model="distilbert-base-uncased-distilled-squad")

@app.route("/generate", methods=["POST"])
def generate():
    try:
        # Parse the input JSON payload
        data = request.get_json()
        question = data.get("input_text")
        context = data.get("context")

        # Validate inputs
        if not question or not context:
            return jsonify({"error": "Both 'input_text' (question) and 'context' are required."}), 400

        # Generate the answer
        result = qa_pipeline(question=question, context=context)
        return jsonify({"answer": result["answer"], "score": result["score"]})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)