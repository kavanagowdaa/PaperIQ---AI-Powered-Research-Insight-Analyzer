"""
Hybrid Chatbot (single-file upload) - Fixed app.py

Fixes:
- Wikipedia fallback only triggers when BOTH similarity and QA confidence are low
- Shows 'source' to know whether answer came from file or Wikipedia
- Single-file upload only

Setup:
# Install packages
pip install flask pdfplumber spacy torch transformers sentence-transformers scikit-learn wikipedia werkzeug
# Download spaCy model
python -m spacy download en_core_web_sm
# Run
python app.py
"""

import os
import uuid
import pdfplumber
from flask import Flask, request, jsonify, render_template_string, send_from_directory
from werkzeug.utils import secure_filename
import spacy
import torch
from transformers import pipeline
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import wikipedia

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
ALLOWED_EXTENSIONS = {"pdf", "txt"}

SIMILARITY_THRESHOLD = 0.65
QA_SCORE_THRESHOLD = 0.4

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Load models
nlp = spacy.load("en_core_web_sm")
device = 0 if torch.cuda.is_available() else -1
qa_pipeline = pipeline(
    "question-answering",
    model="distilbert-base-uncased-distilled-squad",
    framework="pt",
    device=device
)
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# Single-file cache
file_cache = {}

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def extract_text(file_path):
    if file_path.lower().endswith(".pdf"):
        text = ""
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        return text
    else:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()

def chunk_text(text, chunk_size_words=300, overlap_words=50):
    words = text.split()
    if not words:
        return [""]
    chunks = []
    i = 0
    while i < len(words):
        chunk = words[i:i + chunk_size_words]
        chunks.append(" ".join(chunk))
        i += chunk_size_words - overlap_words
    return chunks

def cache_single_file(path, orig_filename):
    text = extract_text(path)
    chunks = chunk_text(text)
    if not chunks:
        chunks = [text or ""]
    embeddings = embedder.encode(chunks, convert_to_numpy=True)
    file_id = str(uuid.uuid4())
    file_cache.clear()
    file_cache[file_id] = {
        "file_id": file_id,
        "filename": orig_filename,
        "path": path,
        "text": text,
        "chunks": chunks,
        "embeddings": embeddings
    }
    return file_id

def get_best_chunk(question):
    if not file_cache:
        return None, "", 0.0, None
    file_id, meta = next(iter(file_cache.items()))
    question_emb = embedder.encode([question], convert_to_numpy=True)
    sims = cosine_similarity(question_emb, meta["embeddings"])[0]
    best_idx = int(sims.argmax())
    best_sim = float(sims[best_idx])
    return file_id, meta["chunks"][best_idx], best_sim, best_idx

def get_wiki_summary(question, sentences=2):
    try:
        return wikipedia.summary(question, sentences=sentences)
    except Exception:
        try:
            results = wikipedia.search(question)
            if results:
                return wikipedia.summary(results[0], sentences=2)
        except Exception:
            return "No information found on Wikipedia."
    return "No information found on Wikipedia."

def answer_question(question):
    response = {
        "question": question,
        "answer": None,
        "confidence": 0.0,
        "source": None,
        "similarity": 0.0,
        "entities_detected": []
    }

    file_id, best_chunk, sim, idx = get_best_chunk(question)
    response["similarity"] = sim
    used_wikipedia = False

    qa_answer = None
    qa_score = 0.0

    if file_id and sim >= SIMILARITY_THRESHOLD:
        try:
            qa_res = qa_pipeline(question=question, context=best_chunk)
            qa_answer = qa_res.get("answer", "").strip()
            qa_score = float(qa_res.get("score", 0.0))
        except Exception:
            qa_answer = None
            qa_score = 0.0

    # Only fallback to Wikipedia if BOTH similarity and QA score are low
    if qa_answer and qa_score >= QA_SCORE_THRESHOLD:
        response["answer"] = qa_answer
        response["confidence"] = qa_score
        response["source"] = "file"
    else:
        wiki_text = get_wiki_summary(question, sentences=2)
        response["answer"] = wiki_text
        response["confidence"] = 1.0
        response["source"] = "wikipedia"
        used_wikipedia = True

    # NER on file if available
    if file_id:
        try:
            text_for_ner = file_cache[file_id]["text"]
            doc = nlp(text_for_ner)
            entities = [(ent.text, ent.label_) for ent in doc.ents][:10]
            response["entities_detected"] = entities
        except Exception:
            response["entities_detected"] = []

    return response

# Frontend HTML
INDEX_HTML = """
<!doctype html>
<html>
<head>
<meta charset="utf-8"/>
<title>PaperIQ Research - ChatBot</title>
<style>
body { font-family: Arial,sans-serif; background:#f5f7fb; margin:0; padding:20px; }
.container { max-width:900px; margin:auto; background:white; border-radius:10px; box-shadow:0 8px 24px rgba(0,0,0,0.08); overflow:hidden; }
header { padding:16px; border-bottom:1px solid #eee; }
main { display:flex; gap:20px; padding:20px; }
.left { flex:1; }
.right { flex:1; border-left:1px dashed #eee; padding-left:18px; }
.chat { height:56vh; overflow:auto; padding:12px; background:#fbfcff; border-radius:8px; border:1px solid #f0f2f8; }
.message { margin:8px 0; padding:10px 12px; border-radius:10px; display:inline-block; max-width:90%; }
.user { background:#0b74ff; color:white; margin-left:auto; }
.bot { background:#eef2ff; color:#000; }
textarea { width:100%; min-height:56px; padding:10px; border-radius:8px; border:1px solid #ddd; resize:vertical; }
button { padding:10px 14px; border-radius:8px; border:none; background:#111827; color:white; cursor:pointer; }
.meta { font-size:13px; color:#555; margin-top:8px; }
.file-info { font-size:13px; margin-top:8px; }
</style>
</head>
<body>
<div class="container">
<header>
<h2>PaperIQ Research - ChatBot</h2>
<div style="font-size:13px;color:#666;">Uploads used as extra context when relevant</div>
</header>
<main>
<div class="left">
<div style="margin-bottom:12px;">
<input id="fileInput" type="file" accept=".pdf,.txt" />
<button id="uploadBtn" type="button">Upload File</button>
<button id="clearBtn" type="button" style="background:#ef4444;margin-left:6px;">Clear File</button>
<div class="file-info" id="fileInfo">No file uploaded.</div>
</div>
<div class="chat" id="chatBox"></div>
<div style="display:flex; gap:8px; margin-top:12px;">
<textarea id="question" placeholder="Ask anything..."></textarea>
<div style="display:flex; flex-direction:column; gap:8px;">
<button id="askBtn">Ask</button>
</div>
</div>
</div>
<div class="right">
<h4>Last Response</h4>
<pre id="lastResponse" style="white-space:pre-wrap;background:#fbfbfe;padding:10px;border-radius:6px;border:1px solid #f1f3f8;"></pre>
<div class="meta">
<p><strong>Behavior:</strong></p>
<ul>
<li>Answer from uploaded file if similarity ≥ {{sim_thresh}} and QA confident</li>
<li>Otherwise, Bot itself answers it</li>
</ul>
</div>
</div>
</main>
</div>
<script>
const uploadBtn = document.getElementById("uploadBtn");
const clearBtn = document.getElementById("clearBtn");
const fileInput = document.getElementById("fileInput");
const fileInfo = document.getElementById("fileInfo");
const askBtn = document.getElementById("askBtn");
const questionInput = document.getElementById("question");
const chatBox = document.getElementById("chatBox");
const lastResponse = document.getElementById("lastResponse");

function appendMessage(text, from="bot") {
  const el = document.createElement("div");
  el.className = "message " + (from === "user" ? "user" : "bot");
  el.textContent = text;
  chatBox.appendChild(el);
  chatBox.scrollTop = chatBox.scrollHeight;
}

uploadBtn.addEventListener("click", async () => {
  const file = fileInput.files[0];
  if (!file) { alert("Select a .pdf or .txt file first."); return; }
  const form = new FormData();
  form.append("file", file);
  fileInfo.textContent = "Uploading...";
  try {
    const res = await fetch("/upload", { method: "POST", body: form });
    const data = await res.json();
    if (data.success) fileInfo.textContent = `Uploaded: ${data.filename}`;
    else fileInfo.textContent = "Upload failed: " + (data.error||"unknown");
  } catch (e) { fileInfo.textContent = "Upload error: "+e; }
});

clearBtn.addEventListener("click", async () => {
  try {
    const res = await fetch("/clear_upload", { method: "POST" });
    const data = await res.json();
    if (data.success) { fileInfo.textContent = "No file uploaded."; appendMessage("Uploaded file cleared."); }
    else appendMessage("Failed to clear file.");
  } catch (e) { appendMessage("Error clearing file: "+e); }
});

askBtn.addEventListener("click", async () => {
  const q = questionInput.value.trim();
  if (!q) return;
  appendMessage(q, "user");
  questionInput.value = "";
  lastResponse.textContent = "Thinking...";
  try {
    const res = await fetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: q })
    });
    const data = await res.json();
    const pretty = `Answer: ${data.answer}\nSource: ${data.source}\nConfidence: ${data.confidence}\nSimilarity: ${data.similarity}\nEntities: ${JSON.stringify(data.entities_detected)}`;
    lastResponse.textContent = pretty;
    appendMessage(data.answer, "bot");
  } catch (e) {
    lastResponse.textContent = "Error: "+e;
    appendMessage("Error: "+e, "bot");
  }
});
</script>
</body>
</html>
""".replace("{{sim_thresh}}", str(SIMILARITY_THRESHOLD))

# Routes
@app.route("/", methods=["GET"])
def index():
    return render_template_string(INDEX_HTML)

@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"success": False, "error": "No file part in request"}), 400
    f = request.files["file"]
    if f.filename == "":
        return jsonify({"success": False, "error": "Empty filename"}), 400
    if not allowed_file(f.filename):
        return jsonify({"success": False, "error": "File type not allowed"}), 400
    filename = secure_filename(f.filename)
    server_name = f"latest_{uuid.uuid4().hex}_{filename}"
    path = os.path.join(app.config["UPLOAD_FOLDER"], server_name)
    try:
        f.save(path)
        file_id = cache_single_file(path, filename)
        return jsonify({"success": True, "file_id": file_id, "filename": filename})
    except Exception as e:
        try: os.remove(path)
        except Exception: pass
        return jsonify({"success": False, "error": f"Failed to process file: {e}"}), 500

@app.route("/clear_upload", methods=["POST"])
def clear_upload():
    if not file_cache: return jsonify({"success": True})
    try:
        fid, meta = next(iter(file_cache.items()))
        try: os.remove(meta["path"])
        except Exception: pass
        file_cache.clear()
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json(force=True)
    question = data.get("question", "").strip()
    if not question: return jsonify({"error": "Question required"}), 400
    result = answer_question(question)
    return jsonify(result)

@app.route("/uploads/<path:filename>", methods=["GET"])
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename, as_attachment=True)

if __name__ == "__main__":
    app.run(debug=True, port=5000)
