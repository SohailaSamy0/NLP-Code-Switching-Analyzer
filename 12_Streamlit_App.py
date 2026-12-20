# Run with: streamlit run 12_Streamlit_App.py
import json
import math
import re
from pathlib import Path
import pandas as pd
import torch
from torch import nn
import streamlit as st

# Keep paths relative to this file
root = Path(__file__).resolve().parent
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def read_json(path):
    with open(root / path, encoding='utf-8') as f:
        return json.load(f)

config = read_json('tokenized_data/config.json')
vocab = read_json('tokenized_data/vocab.json')
labels = config['label_maps']['language']
max_len = config['max_len']
maps = config['label_maps']
normalization = read_json('normalization_dict.json')

class Attention(nn.Module):
    def __init__(self, size, heads):
        super().__init__()
        self.heads = heads
        self.depth = size // heads
        self.q = nn.Linear(size, size)
        self.k = nn.Linear(size, size)
        self.v = nn.Linear(size, size)
        self.out = nn.Linear(size, size)

    def split_heads(self, x):
        batch, length, size = x.shape
        return x.reshape(batch, length, self.heads, self.depth).transpose(1, 2)

    def forward(self, query, key, value, mask):
        q = self.split_heads(self.q(query))
        k = self.split_heads(self.k(key))
        v = self.split_heads(self.v(value))
        # Scaled dot-product attention
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.depth)
        scores = scores.masked_fill(~mask[:, None, None, :], -1e9)
        weights = torch.softmax(scores, dim=-1)
        x = weights @ v
        # Join the attention heads
        x = x.transpose(1, 2).contiguous().reshape(query.size(0), query.size(1), -1)
        return self.out(x)

# Encoder: self-attention and feed-forward network
class Encoder(nn.Module):
    def __init__(self, size, heads):
        super().__init__()
        self.attention = Attention(size, heads)
        self.ff = nn.Sequential(nn.Linear(size, size * 2), nn.ReLU(), nn.Linear(size * 2, size))
        self.norm1 = nn.LayerNorm(size)
        self.norm2 = nn.LayerNorm(size)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x, mask):
        x = self.norm1(x + self.dropout(self.attention(x, x, x, mask)))
        return self.norm2(x + self.dropout(self.ff(x)))

# Decoder: self-attention, cross-attention and feed-forward network
class Decoder(nn.Module):
    def __init__(self, size, heads):
        super().__init__()
        self.self_attention = Attention(size, heads)
        self.cross_attention = Attention(size, heads)
        self.ff = nn.Sequential(nn.Linear(size, size * 2), nn.ReLU(), nn.Linear(size * 2, size))
        self.norm1 = nn.LayerNorm(size)
        self.norm2 = nn.LayerNorm(size)
        self.norm3 = nn.LayerNorm(size)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x, memory, mask):
        x = self.norm1(x + self.dropout(self.self_attention(x, x, x, mask)))
        x = self.norm2(x + self.dropout(self.cross_attention(x, memory, memory, mask)))
        return self.norm3(x + self.dropout(self.ff(x)))

# Complete model with learned positional embeddings
class TransformerTagger(nn.Module):
    def __init__(self, size=64, heads=4):
        super().__init__()
        self.embedding = nn.Embedding(len(vocab), size, padding_idx=0)
        self.position = nn.Embedding(max_len, size)
        self.encoder = Encoder(size, heads)
        self.decoder = Decoder(size, heads)
        self.classifier = nn.Linear(size, len(labels))

    def forward(self, ids, mask):
        positions = torch.arange(ids.size(1), device=ids.device)
        pos = self.position(positions).unsqueeze(0)
        memory = self.encoder(self.embedding(ids) + pos, mask)
        # One positional query per word; no gold labels enter the decoder
        queries = pos.expand(ids.size(0), -1, -1)
        output = self.decoder(queries, memory, mask)
        return self.classifier(output + memory)


# Same architecture as notebook 06
class MultitaskModel(nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import AutoModel
        self.encoder = AutoModel.from_pretrained('FacebookAI/xlm-roberta-base')
        size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.language_head = nn.Linear(size, len(maps['language']))
        self.sentiment_head = nn.Linear(size, len(maps['sentiment']))

    def forward(self, ids, mask):
        hidden = self.dropout(self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state)
        return self.language_head(hidden), self.sentiment_head(hidden[:, 0])

# Load only the selected model and reuse it on later requests
@st.cache_resource(max_entries=1)
def load_model(choice):
    if choice == 'Transformer from scratch':
        model = TransformerTagger()
        model.load_state_dict(torch.load(root / 'saved_models/transformer_scratch.pt', map_location='cpu', weights_only=True))
        return model.to(device).eval(), None, None
    from transformers import AutoTokenizer, AutoModelForTokenClassification, AutoModelForSequenceClassification
    if choice == 'Fine-tuned XLM-R':
        folder = root / 'saved_models/xlmr_language'
        tokenizer = AutoTokenizer.from_pretrained(folder, use_fast=True)
        model = AutoModelForTokenClassification.from_pretrained(folder)
        sentiment = AutoModelForSequenceClassification.from_pretrained(root / 'saved_models/xlmr_sentiment')
        return model.to(device).eval(), tokenizer, sentiment.to(device).eval()
    folder = root / 'saved_models/multitask'
    tokenizer = AutoTokenizer.from_pretrained(folder, use_fast=True)
    model = MultitaskModel()
    model.load_state_dict(torch.load(folder / 'model.pt', map_location='cpu', weights_only=True))
    return model.to(device).eval(), tokenizer, None

@torch.no_grad()
def analyze(text, choice):
    tokens = re.findall(r"\w+(?:['’]\w+)*|[^\w\s]", text)
    if not tokens:
        raise ValueError('Enter some text first.')
    model, tokenizer, sentiment_model = load_model(choice)
    sentiment = 'Not supported by Model 1'
    names = {v: k for k, v in labels.items()}
    sentiment_names = {v: k for k, v in maps['sentiment'].items()}
    if tokenizer is None:
        if len(tokens) > max_len:
            raise ValueError(f'Maximum {max_len} words for Model 1.')
        ids = torch.tensor([[vocab.get(t, 1) for t in tokens]], device=device)
        tags = [names[i] for i in model(ids, ids != 0).argmax(-1)[0].tolist()]
    else:
        enc = tokenizer(tokens, is_split_into_words=True, return_tensors='pt')
        if enc['input_ids'].shape[1] > 128:
            raise ValueError('Please enter a shorter sentence (128 subwords maximum).')
        word_ids = enc.word_ids()
        enc = enc.to(device)
        if sentiment_model is None:
            language, score = model(enc['input_ids'], enc['attention_mask'])
        else:
            language = model(**enc).logits
            sent_input = tokenizer(text, return_tensors='pt', truncation=True, max_length=128).to(device)
            score = sentiment_model(**sent_input).logits
        pred = language.argmax(-1)[0].tolist()
        tags = [names[pred[word_ids.index(i)]] for i in range(len(tokens))]
        sentiment = sentiment_names[score.argmax(-1).item()]
    normalized = [normalization.get(t.lower(), t) if tag == 'Franco' else t for t, tag in zip(tokens, tags)]
    return pd.DataFrame({'Token': tokens, 'Language': tags, 'Normalized': normalized}), ' '.join(normalized), sentiment

st.set_page_config(page_title='Code-Switching Analyzer')
st.title('Code-Switching Analyzer')
st.caption('Arabic | English | Franco')
text = st.text_area('Enter a sentence', 'ana بحب el movie ده')
choices = ['Transformer from scratch', 'Fine-tuned XLM-R', 'Multitask XLM-R']
selected = st.selectbox('Select a model', choices)
compare = st.checkbox('Compare all three models')
if st.button('Analyze', type='primary'):
    for choice in choices if compare else [selected]:
        st.subheader(choice)
        try:
            with st.spinner('Analyzing...'):
                table, normalized, sentiment = analyze(text, choice)
            st.dataframe(table, hide_index=True)
            st.write('Normalized text:', normalized)
            st.write('Sentiment:', sentiment)
        except (OSError, ValueError, RuntimeError) as error:
            st.warning(f'Model unavailable or input invalid: {error}')
