"""
Sentiment Studio - Flask app for RNN.pkl (Keras SimpleRNN text classifier)

Why no TensorFlow?  Vercel's serverless limit is 250 MB and TensorFlow alone is
bigger. Your pickle contains a Keras archive (config + weights). We read the
weights straight from the file and run the RNN forward pass with NumPy, so the
deployment stays tiny and starts fast. Results match the Keras model.

Model: Embedding(5000, 32) -> SimpleRNN(32, tanh) -> Dense(1, sigmoid), maxlen=50
"""
import io
import json
import os
import re
import urllib.request
import zipfile

import h5py
import numpy as np
from flask import Flask, jsonify, render_template_string, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "RNN.pkl")
WORD_INDEX_LOCAL = os.path.join(BASE_DIR, "imdb_word_index.json")
WORD_INDEX_CACHE = "/tmp/imdb_word_index.json"  # Vercel only allows writing to /tmp
WORD_INDEX_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/imdb_word_index.json"

VOCAB_SIZE = 5000   # Embedding input_dim
MAX_LEN = 50        # model input length
INDEX_FROM = 3      # keras imdb offset: 0 pad, 1 start, 2 unknown
THRESHOLD = 0.5     # sigmoid output >= 0.5 -> positive

app = Flask(__name__)

# --------------------------------------------------------------------------
# Model loading (lazy + cached so cold starts stay fast)
# --------------------------------------------------------------------------
_model = None
_word_index = None


def load_model():
    """Read weights from the Keras archive that is embedded inside RNN.pkl."""
    global _model
    if _model is not None:
        return _model
    with open(MODEL_PATH, "rb") as f:
        raw = f.read()
    start = raw.find(b"PK\x03\x04")  # start of the embedded .keras zip
    if start == -1:
        raise RuntimeError("RNN.pkl does not contain a Keras model archive.")
    archive = zipfile.ZipFile(io.BytesIO(raw[start:]))
    with h5py.File(io.BytesIO(archive.read("model.weights.h5")), "r") as h5:
        _model = {
            "emb": h5["layers/embedding/vars/0"][()].astype(np.float32),
            "Wx": h5["layers/simple_rnn/cell/vars/0"][()].astype(np.float32),
            "Wh": h5["layers/simple_rnn/cell/vars/1"][()].astype(np.float32),
            "b": h5["layers/simple_rnn/cell/vars/2"][()].astype(np.float32),
            "Wd": h5["layers/dense/vars/0"][()].astype(np.float32),
            "bd": h5["layers/dense/vars/1"][()].astype(np.float32),
        }
    return _model


def load_word_index():
    global _word_index
    if _word_index is not None:
        return _word_index
    for path in (WORD_INDEX_LOCAL, WORD_INDEX_CACHE):
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                _word_index = json.load(f)
            return _word_index
    try:
        with urllib.request.urlopen(WORD_INDEX_URL, timeout=20) as r:
            data = r.read()
        with open(WORD_INDEX_CACHE, "wb") as f:
            f.write(data)
        _word_index = json.loads(data)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "Could not load imdb_word_index.json. Put the file next to app.py "
            "(see README steps) or allow internet access."
        ) from exc
    return _word_index


# --------------------------------------------------------------------------
# Inference
# --------------------------------------------------------------------------
def encode(text):
    """Text -> (padded int array of length 50, token report for the UI)."""
    wi = load_word_index()
    words = re.findall(r"[a-z0-9']+", text.lower())
    ids, report = [1], []  # 1 = start token, same as keras imdb
    for w in words:
        idx = wi.get(w)
        known = idx is not None and (idx + INDEX_FROM) < VOCAB_SIZE
        ids.append(idx + INDEX_FROM if known else 2)
        report.append({"word": w, "known": bool(known)})
    ids = ids[-MAX_LEN:]  # keep the last 50 tokens (pre-truncating)
    padded = np.zeros(MAX_LEN, dtype=np.int64)
    padded[MAX_LEN - len(ids):] = ids  # pre-padding with zeros
    return padded, report, len(words)


def predict_proba(tokens):
    m = load_model()
    x = m["emb"][tokens]                      # (50, 32)
    h = np.zeros(m["Wh"].shape[0], dtype=np.float32)
    for t in range(x.shape[0]):
        h = np.tanh(x[t] @ m["Wx"] + h @ m["Wh"] + m["b"])
    z = float((h @ m["Wd"] + m["bd"]).reshape(-1)[0])
    return 1.0 / (1.0 + np.exp(-z))


def explain(prob, n_words, n_known):
    """Turn the raw number into plain, human language."""
    pos = prob >= THRESHOLD
    confidence = prob if pos else 1 - prob
    pct = round(confidence * 100, 1)

    if confidence >= 0.90:
        strength, adverb = "very strongly", "clearly"
    elif confidence >= 0.75:
        strength, adverb = "fairly strongly", "mostly"
    elif confidence >= 0.60:
        strength, adverb = "slightly", "somewhat"
    else:
        strength, adverb = "only barely", "barely"

    if confidence < 0.60:
        label, emoji = "Mixed / Neutral", "🤔"
        headline = "This one is hard to call"
        summary = (
            f"The model is almost split down the middle ({round(prob*100,1)}% positive). "
            "The text probably has both good and bad points, or it is neutral."
        )
    elif pos:
        label, emoji = "Positive", "😊"
        headline = "This sounds happy and approving"
        summary = (
            f"The model feels the writer is {adverb} satisfied. The text leans "
            f"{strength} positive, with {pct}% confidence."
        )
    else:
        label, emoji = "Negative", "😞"
        headline = "This sounds unhappy or critical"
        summary = (
            f"The model feels the writer is {adverb} dissatisfied. The text leans "
            f"{strength} negative, with {pct}% confidence."
        )

    notes = []
    if n_words < 5:
        notes.append("Very short text: add a few more words for a more reliable reading.")
    if n_words > MAX_LEN - 1:
        notes.append(f"Only the last {MAX_LEN - 1} words were used because the model reads a fixed length.")
    if n_words and n_known / n_words < 0.6:
        notes.append("Many words are unknown to the model, so treat this result with care.")
    return {
        "label": label, "emoji": emoji, "headline": headline,
        "summary": summary, "confidence_pct": pct, "notes": notes,
    }


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
@app.route("/")
def home():
    return render_template_string(PAGE)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True) or {}
    text = (payload.get("text") or "").strip()
    if not text:
        return jsonify(error="Please type or paste some text first."), 400
    if len(text) > 5000:
        return jsonify(error="Text is too long. Keep it under 5,000 characters."), 400
    try:
        tokens, report, n_words = encode(text)
        if n_words == 0:
            return jsonify(error="No readable words found. Try plain English text."), 400
        prob = predict_proba(tokens)
    except Exception as exc:  # noqa: BLE001
        return jsonify(error=f"Prediction failed: {exc}"), 500
    n_known = sum(1 for r in report if r["known"])
    result = explain(prob, n_words, n_known)
    result.update(
        probability=round(prob, 4),
        positive_pct=round(prob * 100, 1),
        negative_pct=round((1 - prob) * 100, 1),
        words=report[-(MAX_LEN - 1):],
        word_count=n_words,
        known_count=n_known,
    )
    return jsonify(result)


@app.route("/api/health")
def health():
    try:
        load_model()
        return jsonify(status="ok")
    except Exception as exc:  # noqa: BLE001
        return jsonify(status="error", detail=str(exc)), 500


# --------------------------------------------------------------------------
# UI (single page, light + dark, pastel palette)
# --------------------------------------------------------------------------
PAGE = r"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sentiment Studio</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=Figtree:wght@400;500;600&display=swap" rel="stylesheet">
<style>
:root{
  --bg:#f3f1fb; --bg2:#e9f6f3; --surface:#ffffffcc; --surface-solid:#fff;
  --ink:#2c2a45; --muted:#6f6c8c; --line:#e1def2;
  --lilac:#b9a8f5; --mint:#9fe3cf; --peach:#ffc9b8; --sky:#a9d6fb; --rose:#f7b5cf;
  --pos:#5cc8a6; --pos-soft:#dcf6ee; --neg:#ef8fa8; --neg-soft:#fde4ec;
  --neu:#e7c36a; --neu-soft:#fbf1d3;
  --accent:#8f7bea; --accent-ink:#fff; --shadow:0 18px 50px -22px #6b5bb866;
}
[data-theme="dark"]{
  --bg:#17162a; --bg2:#14222a; --surface:#232240cc; --surface-solid:#232240;
  --ink:#ecebfb; --muted:#a3a1c4; --line:#38365c;
  --pos:#7fdcbe; --pos-soft:#1d3b38; --neg:#f4a1b8; --neg-soft:#43243a;
  --neu:#ecd085; --neu-soft:#40371f;
  --accent:#a99af2; --accent-ink:#1b1935; --shadow:0 18px 50px -22px #000a;
}
*{box-sizing:border-box;margin:0}
html{scroll-behavior:smooth}
body{
  font-family:Figtree,system-ui,sans-serif;color:var(--ink);min-height:100vh;
  background:
    radial-gradient(900px 500px at 8% -10%,color-mix(in srgb,var(--lilac) 45%,transparent),transparent 60%),
    radial-gradient(800px 500px at 100% 0%,color-mix(in srgb,var(--sky) 40%,transparent),transparent 60%),
    radial-gradient(700px 500px at 50% 110%,color-mix(in srgb,var(--peach) 35%,transparent),transparent 60%),
    linear-gradient(160deg,var(--bg),var(--bg2));
  background-attachment:fixed;transition:background .4s,color .3s;
}
.wrap{max-width:1080px;margin:0 auto;padding:28px 20px 60px}
header{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:34px}
.brand{display:flex;align-items:center;gap:12px;font-family:"Bricolage Grotesque",sans-serif;font-weight:700;font-size:1.25rem}
.logo{width:40px;height:40px;border-radius:13px;background:conic-gradient(from 200deg,var(--lilac),var(--mint),var(--peach),var(--lilac));display:grid;place-items:center;box-shadow:var(--shadow)}
.logo i{width:16px;height:16px;border-radius:50%;background:var(--surface-solid)}
.tools{display:flex;gap:8px}
.icon-btn{border:1px solid var(--line);background:var(--surface);color:var(--ink);border-radius:12px;height:40px;padding:0 14px;cursor:pointer;font:inherit;font-weight:500;backdrop-filter:blur(8px);transition:transform .15s,border-color .2s}
.icon-btn:hover{transform:translateY(-1px);border-color:var(--accent)}
.icon-btn:focus-visible,button:focus-visible,textarea:focus-visible,.chip:focus-visible{outline:3px solid color-mix(in srgb,var(--accent) 60%,transparent);outline-offset:2px}
h1{font-family:"Bricolage Grotesque",sans-serif;font-weight:700;font-size:clamp(2rem,5vw,3.3rem);line-height:1.05;letter-spacing:-.02em;max-width:15ch}
.lead{color:var(--muted);margin-top:14px;max-width:52ch;font-size:1.05rem;line-height:1.55}
.grid{display:grid;grid-template-columns:1.15fr .85fr;gap:22px;margin-top:30px}
@media(max-width:860px){.grid{grid-template-columns:1fr}}
.card{background:var(--surface);border:1px solid var(--line);border-radius:24px;padding:22px;box-shadow:var(--shadow);backdrop-filter:blur(14px)}
.card h2{font-family:"Bricolage Grotesque",sans-serif;font-size:1.1rem;margin-bottom:12px}
textarea{width:100%;min-height:190px;resize:vertical;border-radius:16px;border:1.5px solid var(--line);background:var(--surface-solid);color:var(--ink);padding:16px;font:inherit;line-height:1.6;transition:border-color .2s}
textarea:focus{border-color:var(--accent);outline:none}
.row{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-top:12px;flex-wrap:wrap}
.counter{color:var(--muted);font-size:.9rem}
.counter b{color:var(--ink);font-weight:600}
.chips{display:flex;gap:8px;flex-wrap:wrap;margin-top:16px}
.chip{border:1px solid var(--line);background:var(--surface-solid);color:var(--ink);border-radius:999px;padding:7px 14px;font:inherit;font-size:.88rem;cursor:pointer;transition:all .15s}
.chip:hover{background:color-mix(in srgb,var(--lilac) 35%,var(--surface-solid));border-color:var(--lilac)}
.chip.p:hover{background:var(--pos-soft);border-color:var(--pos)}
.chip.n:hover{background:var(--neg-soft);border-color:var(--neg)}
.btns{display:flex;gap:10px}
.primary{border:0;border-radius:14px;padding:12px 22px;font:inherit;font-weight:600;cursor:pointer;color:var(--accent-ink);background:linear-gradient(135deg,var(--accent),color-mix(in srgb,var(--accent) 55%,var(--sky)));box-shadow:0 10px 24px -12px var(--accent);transition:transform .15s,opacity .2s}
.primary:hover{transform:translateY(-2px)}
.primary:disabled{opacity:.6;cursor:wait;transform:none}
.ghost{border:1px solid var(--line);background:transparent;color:var(--ink);border-radius:14px;padding:12px 18px;font:inherit;font-weight:500;cursor:pointer}
.ghost:hover{border-color:var(--accent)}
kbd{font:inherit;font-size:.78rem;border:1px solid var(--line);border-radius:6px;padding:1px 6px;color:var(--muted)}
.empty{display:grid;place-items:center;text-align:center;min-height:300px;color:var(--muted);gap:10px}
.empty .blob{width:84px;height:84px;border-radius:30% 70% 60% 40%/50% 40% 60% 50%;background:conic-gradient(from 90deg,var(--lilac),var(--mint),var(--peach));opacity:.8;animation:morph 8s ease-in-out infinite}
@keyframes morph{50%{border-radius:60% 40% 30% 70%/40% 60% 40% 60%;transform:rotate(25deg)}}
.hidden{display:none}
.verdict{display:flex;gap:14px;align-items:center;padding:16px;border-radius:18px;margin-bottom:16px}
.verdict.pos{background:var(--pos-soft)}.verdict.neg{background:var(--neg-soft)}.verdict.neu{background:var(--neu-soft)}
.verdict .emo{font-size:2.4rem;animation:pop .5s cubic-bezier(.3,1.6,.5,1)}
@keyframes pop{from{transform:scale(.3);opacity:0}}
.verdict h3{font-family:"Bricolage Grotesque",sans-serif;font-size:1.3rem}
.verdict p{color:var(--muted);font-size:.92rem;margin-top:2px}
.summary{line-height:1.6;margin-bottom:18px}
.meter{position:relative;height:16px;border-radius:99px;background:linear-gradient(90deg,var(--neg),var(--neu),var(--pos));margin:26px 0 8px}
.pin{position:absolute;top:50%;width:26px;height:26px;border-radius:50%;background:var(--surface-solid);border:4px solid var(--accent);transform:translate(-50%,-50%);left:50%;transition:left .9s cubic-bezier(.2,.9,.3,1.1);box-shadow:0 4px 12px #0003}
.scale{display:flex;justify-content:space-between;color:var(--muted);font-size:.82rem}
.bars{display:grid;gap:10px;margin:18px 0}
.bar{display:grid;grid-template-columns:78px 1fr 52px;align-items:center;gap:10px;font-size:.9rem}
.track{height:10px;border-radius:99px;background:var(--line);overflow:hidden}
.fill{height:100%;width:0;border-radius:99px;transition:width .9s cubic-bezier(.2,.9,.3,1)}
.fill.p{background:var(--pos)}.fill.n{background:var(--neg)}
.words{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}
.w{padding:3px 9px;border-radius:8px;font-size:.88rem;background:var(--pos-soft);border:1px solid transparent}
.w.unk{background:transparent;border:1px dashed var(--line);color:var(--muted)}
.note{margin-top:12px;padding:10px 14px;border-radius:12px;background:var(--neu-soft);font-size:.9rem}
.sub{color:var(--muted);font-size:.88rem;margin-top:14px}
.history{margin-top:22px}
.hist-head{display:flex;justify-content:space-between;align-items:center}
.item{display:flex;gap:12px;align-items:center;padding:10px 12px;border-radius:14px;border:1px solid var(--line);background:var(--surface-solid);margin-top:8px;cursor:pointer;transition:border-color .2s}
.item:hover{border-color:var(--accent)}
.item span.t{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-size:.92rem}
.tag{font-size:.78rem;padding:3px 10px;border-radius:99px;font-weight:600}
.tag.pos{background:var(--pos-soft)}.tag.neg{background:var(--neg-soft)}.tag.neu{background:var(--neu-soft)}
.toast{position:fixed;left:50%;bottom:26px;transform:translate(-50%,40px);background:var(--ink);color:var(--bg);padding:10px 18px;border-radius:12px;opacity:0;transition:.3s;pointer-events:none}
.toast.show{opacity:1;transform:translate(-50%,0)}
.spin{display:inline-block;width:14px;height:14px;border:2px solid #fff6;border-top-color:currentColor;border-radius:50%;animation:s .7s linear infinite;vertical-align:-2px;margin-right:8px}
@keyframes s{to{transform:rotate(360deg)}}
footer{margin-top:36px;color:var(--muted);font-size:.85rem;text-align:center}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand"><div class="logo"><i></i></div>Sentiment Studio</div>
    <div class="tools">
      <button class="icon-btn" id="themeBtn" aria-label="Toggle light and dark theme">🌙 Dark</button>
    </div>
  </header>

  <h1>Find out how your text feels</h1>
  <p class="lead">Paste a review, comment or message. The RNN model reads it and tells you, in plain words, whether it sounds positive, negative or somewhere in between.</p>

  <div class="grid">
    <section class="card">
      <h2>Your text</h2>
      <textarea id="text" placeholder="Example: The story was warm and funny, and the acting felt real." maxlength="5000"></textarea>
      <div class="row">
        <div class="counter"><b id="wc">0</b> words &nbsp;·&nbsp; <b id="cc">0</b> / 5000 characters</div>
        <div class="btns">
          <button class="ghost" id="clear">Clear</button>
          <button class="primary" id="go">Analyze text</button>
        </div>
      </div>
      <p class="sub">Tip: press <kbd>Ctrl</kbd> + <kbd>Enter</kbd> to analyze. Works best with English movie or product reviews.</p>
      <div class="chips" aria-label="Sample texts">
        <button class="chip p" data-t="An absolutely wonderful film. The acting was brilliant, the story moved me, and I loved every minute of it.">Glowing review</button>
        <button class="chip n" data-t="A boring, badly written mess. The plot made no sense and I wasted two hours of my life on this terrible movie.">Harsh review</button>
        <button class="chip" data-t="The visuals were beautiful but the story dragged and the ending felt rushed. Some parts were good, others were not.">Mixed feelings</button>
        <button class="chip" id="rand">Surprise me</button>
      </div>
    </section>

    <section class="card" aria-live="polite">
      <h2>What the model thinks</h2>
      <div id="empty" class="empty"><div class="blob"></div><div>Your result will appear here.<br>Try a sample on the left.</div></div>
      <div id="result" class="hidden">
        <div class="verdict" id="verdict"><div class="emo" id="emo"></div><div><h3 id="label"></h3><p id="headline"></p></div></div>
        <p class="summary" id="summary"></p>
        <div class="meter"><div class="pin" id="pin"></div></div>
        <div class="scale"><span>Negative</span><span>Neutral</span><span>Positive</span></div>
        <div class="bars">
          <div class="bar"><span>Positive</span><div class="track"><div class="fill p" id="fp"></div></div><b id="vp"></b></div>
          <div class="bar"><span>Negative</span><div class="track"><div class="fill n" id="fn"></div></div><b id="vn"></b></div>
        </div>
        <div id="notes"></div>
        <h2 style="margin-top:18px;font-size:.98rem">Words the model understood</h2>
        <div class="words" id="words"></div>
        <p class="sub" id="wordsub"></p>
        <div class="row"><button class="ghost" id="copy">Copy result</button></div>
      </div>
    </section>
  </div>

  <section class="card history" id="histCard">
    <div class="hist-head"><h2>Recent checks</h2><button class="ghost" id="clearHist" style="padding:6px 12px">Clear history</button></div>
    <div id="hist"><p class="sub">Nothing yet. Your last 6 checks are saved on this device only.</p></div>
  </section>

  <footer>Runs a Keras SimpleRNN model with NumPy · Results are a guide, not a verdict.</footer>
</div>
<div class="toast" id="toast"></div>

<script>
const $=id=>document.getElementById(id);
const root=document.documentElement;
const store={get(k,d){try{return JSON.parse(localStorage.getItem(k))??d}catch{return d}},set(k,v){try{localStorage.setItem(k,JSON.stringify(v))}catch{}}};

/* theme */
function setTheme(t){root.dataset.theme=t;$('themeBtn').textContent=t==='dark'?'☀️ Light':'🌙 Dark';store.set('theme',t)}
setTheme(store.get('theme',matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light'));
$('themeBtn').onclick=()=>setTheme(root.dataset.theme==='dark'?'light':'dark');

/* counters */
function count(){const v=$('text').value;$('cc').textContent=v.length;$('wc').textContent=(v.trim().match(/\S+/g)||[]).length}
$('text').addEventListener('input',count);
$('clear').onclick=()=>{$('text').value='';count();$('text').focus()};

const samples=[
 "I could not stop smiling. A heartfelt, clever movie with a perfect cast.",
 "Worst film I have seen this year. Dull, predictable and way too long.",
 "It was okay. A few good scenes, but nothing I would watch again.",
 "What a delightful surprise, funny, touching and beautifully shot.",
 "The dialogue was awful and the acting was even worse. Total disappointment."];
document.querySelectorAll('.chip[data-t]').forEach(c=>c.onclick=()=>{$('text').value=c.dataset.t;count();analyze()});
$('rand').onclick=()=>{$('text').value=samples[Math.floor(Math.random()*samples.length)];count();analyze()};

function toast(m){const t=$('toast');t.textContent=m;t.classList.add('show');setTimeout(()=>t.classList.remove('show'),1800)}
const cls=l=>l==='Positive'?'pos':l==='Negative'?'neg':'neu';
let last=null;

async function analyze(){
  const text=$('text').value.trim();
  if(!text){toast('Type or paste some text first');$('text').focus();return}
  const b=$('go');b.disabled=true;b.innerHTML='<span class="spin"></span>Reading…';
  try{
    const r=await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text})});
    const d=await r.json();
    if(!r.ok)throw new Error(d.error||'Something went wrong');
    show(d,text);
  }catch(e){toast(e.message)}
  finally{b.disabled=false;b.textContent='Analyze text'}
}
$('go').onclick=analyze;
$('text').addEventListener('keydown',e=>{if((e.ctrlKey||e.metaKey)&&e.key==='Enter')analyze()});

function show(d,text){
  last=d;
  $('empty').classList.add('hidden');$('result').classList.remove('hidden');
  const c=cls(d.label);
  $('verdict').className='verdict '+c;
  $('emo').textContent=d.emoji;$('label').textContent=d.label;$('headline').textContent=d.headline;
  $('summary').textContent=d.summary;
  $('pin').style.left='50%';$('fp').style.width='0';$('fn').style.width='0';
  requestAnimationFrame(()=>requestAnimationFrame(()=>{
    $('pin').style.left=Math.min(97,Math.max(3,d.positive_pct))+'%';
    $('fp').style.width=d.positive_pct+'%';$('fn').style.width=d.negative_pct+'%';
  }));
  $('vp').textContent=d.positive_pct+'%';$('vn').textContent=d.negative_pct+'%';
  $('notes').innerHTML='';
  d.notes.forEach(n=>{const x=document.createElement('div');x.className='note';x.textContent=n;$('notes').appendChild(x)});
  $('words').innerHTML='';
  d.words.forEach(w=>{const s=document.createElement('span');s.className='w'+(w.known?'':' unk');s.textContent=w.word;s.title=w.known?'Known word':'Unknown to the model';$('words').appendChild(s)});
  $('wordsub').textContent=`${d.known_count} of ${d.word_count} words were recognised. Dashed words are unknown to the model.`;
  saveHist(text,d);
}

$('copy').onclick=async()=>{
  if(!last)return;
  const t=`${last.emoji} ${last.label} (${last.confidence_pct}% confidence)\n${last.summary}`;
  try{await navigator.clipboard.writeText(t);toast('Result copied')}catch{toast('Copy not supported here')}
};

/* history */
function saveHist(text,d){
  let h=store.get('hist',[]).filter(x=>x.text!==text);
  h.unshift({text,label:d.label,pct:d.confidence_pct});h=h.slice(0,6);store.set('hist',h);renderHist();
}
function renderHist(){
  const h=store.get('hist',[]);const box=$('hist');
  if(!h.length){box.innerHTML='<p class="sub">Nothing yet. Your last 6 checks are saved on this device only.</p>';return}
  box.innerHTML='';
  h.forEach(x=>{
    const el=document.createElement('div');el.className='item';el.tabIndex=0;
    el.innerHTML=`<span class="t"></span><span class="tag ${cls(x.label)}">${x.label} · ${x.pct}%</span>`;
    el.querySelector('.t').textContent=x.text;
    const open=()=>{$('text').value=x.text;count();analyze();scrollTo({top:0,behavior:'smooth'})};
    el.onclick=open;el.onkeydown=e=>{if(e.key==='Enter')open()};
    box.appendChild(el);
  });
}
$('clearHist').onclick=()=>{store.set('hist',[]);renderHist();toast('History cleared')};
renderHist();count();
</script>
</body>
</html>"""

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=True)
