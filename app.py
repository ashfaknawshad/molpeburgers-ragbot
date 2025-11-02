from flask import Flask, request, jsonify
from flask_cors import CORS
from chatbot import get_rag_chain
import traceback # Import the traceback module

app = Flask(__name__)
CORS(app)

print("Loading RAG chain... This may take a moment.")
rag_chain = get_rag_chain()
print("RAG chain loaded and server is ready.")

@app.route('/ask', methods=['POST'])
def ask_bot():
    data = request.get_json()
    question = data.get('question')

    if not question:
        return jsonify({'error': 'No question provided'}), 400

    try:
        answer = rag_chain.invoke(question)
        return jsonify({'answer': answer})
    except Exception as e:
        # This will now print the full error traceback to your server console
        print("!!! AN ERROR OCCURRED !!!")
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)