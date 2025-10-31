from flask import Flask, render_template, request, jsonify, send_file
import time
import re
import urllib.parse
import pandas as pd
import numpy as np
import pickle
import os
import json
from collections import Counter
from datetime import datetime
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.service import Service
from selenium.common.exceptions import NoSuchElementException
import base64
from io import BytesIO

# NLP Libraries
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk import pos_tag
from nltk.chunk import ne_chunk
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# Machine Learning & Vectorization
from sklearn.feature_extraction.text import TfidfVectorizer
from gensim.models import Word2Vec

# Visualization
import matplotlib
matplotlib.use('Agg')  # Non-GUI backend
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

# Setup Flask
app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'

# Global variables untuk menyimpan hasil
RESULTS = {
    'status': 'idle',
    'progress': 0,
    'message': '',
    'data': None
}

# Download NLTK data if needed
def ensure_nltk_data():
    """Ensure all required NLTK data is downloaded"""
    required = ['stopwords', 'punkt', 'averaged_perceptron_tagger', 'maxent_ne_chunker', 'words']
    for item in required:
        try:
            nltk.data.find(f'tokenizers/{item}') if item == 'punkt' else nltk.data.find(f'corpora/{item}')
        except LookupError:
            nltk.download(item, quiet=True)

ensure_nltk_data()

# ==================== SCRAPING FUNCTIONS ====================

def get_chromedriver():
    """
    Get ChromeDriver with smart fallback:
    1. Try Selenium Manager (auto download)
    2. Try local chromedriver folder
    3. Try system PATH
    """
    local_paths = [
        'chromedriver/chromedriver.exe',
        'chromedriver.exe',
        'C:/chromedriver/chromedriver.exe',
        os.path.join(os.getcwd(), 'chromedriver', 'chromedriver.exe'),
        os.path.join(os.getcwd(), 'chromedriver.exe'),
    ]
    
    for path in local_paths:
        if os.path.exists(path):
            print(f"✓ ChromeDriver ditemukan: {path}")
            return path
    
    print("✓ Menggunakan Selenium Manager (auto download)")
    return None

def scrape_google_scholar(keyword: str, jumlah_artikel: int, tahun_mulai: int = None, tahun_akhir: int = None) -> list:
    """Scrape articles from Google Scholar with year filter"""
    hasil = []
    driver = None
    
    try:
        RESULTS['status'] = 'scraping'
        RESULTS['message'] = 'Memulai browser Chrome...'
        
        options = webdriver.ChromeOptions()
        options.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36")
        options.add_argument("--start-maximized")
        options.add_argument("--disable-blink-features=AutomationControlled")
        options.add_experimental_option("excludeSwitches", ["enable-automation"])
        
        chromedriver_path = get_chromedriver()
        
        if chromedriver_path:
            from selenium.webdriver.chrome.service import Service
            service = Service(chromedriver_path)
            driver = webdriver.Chrome(service=service, options=options)
        else:
            driver = webdriver.Chrome(options=options)
        
        query = urllib.parse.quote_plus(keyword)
        url = f"https://scholar.google.com/scholar?q={query}"
        
        if tahun_mulai and tahun_akhir:
            url += f"&as_ylo={tahun_mulai}&as_yhi={tahun_akhir}"
        
        RESULTS['message'] = f'Mengakses Google Scholar: {keyword}'
        driver.get(url)
        time.sleep(3)
        
        if "gs_captcha_ccl" in driver.page_source:
            RESULTS['message'] = 'CAPTCHA terdeteksi! Menunggu...'
            input("Selesaikan CAPTCHA di browser, lalu tekan Enter...")
        
        RESULTS['message'] = f'Scraping hingga {jumlah_artikel} artikel...'
        
        while len(hasil) < jumlah_artikel:
            results = driver.find_elements(By.CSS_SELECTOR, "div.gs_ri")
            if not results:
                break
            
            for result in results:
                if len(hasil) >= jumlah_artikel:
                    break
                try:
                    judul = result.find_element(By.CSS_SELECTOR, "h3.gs_rt a").text
                    abstrak = result.find_element(By.CSS_SELECTOR, "div.gs_rs").text
                    
                    if abstrak:
                        hasil.append({'judul': judul, 'abstrak': abstrak})
                        RESULTS['progress'] = int((len(hasil) / jumlah_artikel) * 30)  # 0-30% for scraping
                        RESULTS['message'] = f'Artikel ditemukan: {len(hasil)}/{jumlah_artikel}'
                except NoSuchElementException:
                    continue
            
            if len(hasil) >= jumlah_artikel:
                break
            
            try:
                next_button = driver.find_element(By.CSS_SELECTOR, "button.gs_btnPR")
                driver.execute_script("arguments[0].click();", next_button)
                time.sleep(3)
            except NoSuchElementException:
                break
        
        return hasil
        
    except Exception as e:
        RESULTS['message'] = f'Error: {str(e)}'
        return []
    finally:
        if driver:
            driver.quit()

# ==================== PREPROCESSING FUNCTIONS ====================

def basic_preprocessing(text):
    """Basic text preprocessing"""
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = word_tokenize(text)
    
    list_stopwords = set(stopwords.words('indonesian'))
    tokens_filtered = [word for word in tokens if word not in list_stopwords and len(word) > 2]
    
    factory = StemmerFactory()
    stemmer = factory.create_stemmer()
    tokens_stemmed = [stemmer.stem(word) for word in tokens_filtered]
    
    cleaned_text = ' '.join(tokens_stemmed)
    return cleaned_text, tokens_stemmed

def word_frequency_analysis(tokens_list, top_n=20):
    """Word frequency analysis"""
    all_tokens = [token for tokens in tokens_list for token in tokens]
    word_freq = Counter(all_tokens)
    most_common = word_freq.most_common(top_n)
    return word_freq, most_common

def tfidf_analysis(documents, top_n=15):
    """TF-IDF analysis"""
    vectorizer = TfidfVectorizer(max_features=100)
    tfidf_matrix = vectorizer.fit_transform(documents)
    feature_names = vectorizer.get_feature_names_out()
    
    tfidf_scores = np.asarray(tfidf_matrix.mean(axis=0)).ravel()
    top_indices = tfidf_scores.argsort()[-top_n:][::-1]
    
    top_words = [(feature_names[idx], float(tfidf_scores[idx])) for idx in top_indices]
    return vectorizer, tfidf_matrix, top_words

def word2vec_training(tokens_list, vector_size=100, window=5, min_count=2):
    """Train Word2Vec model"""
    model = Word2Vec(sentences=tokens_list, 
                     vector_size=vector_size, 
                     window=window, 
                     min_count=min_count, 
                     workers=4,
                     epochs=10)
    
    # Get similar words for top tokens
    vocab_words = list(model.wv.index_to_key)[:10]
    similar_words = {}
    for word in vocab_words:
        try:
            similar = model.wv.most_similar(word, topn=3)
            similar_words[word] = [w[0] for w in similar]
        except:
            pass
    
    return model, similar_words

def pos_tagging_analysis(text_samples, max_samples=5):
    """POS tagging analysis"""
    all_pos_tags = []
    
    for text in text_samples[:max_samples]:
        tokens = word_tokenize(text.lower())
        pos_tags = pos_tag(tokens)
        all_pos_tags.extend(pos_tags)
    
    pos_freq = Counter([tag for word, tag in all_pos_tags])
    return all_pos_tags, dict(pos_freq.most_common(10))

def ner_analysis(text_samples, max_samples=5):
    """Named Entity Recognition"""
    all_entities = []
    
    for text in text_samples[:max_samples]:
        sentences = sent_tokenize(text)
        for sent in sentences[:2]:
            tokens = word_tokenize(sent)
            pos_tags = pos_tag(tokens)
            named_entities = ne_chunk(pos_tags)
            
            for chunk in named_entities:
                if hasattr(chunk, 'label'):
                    entity = ' '.join(c[0] for c in chunk)
                    entity_type = chunk.label()
                    all_entities.append((entity, entity_type))
    
    entity_freq = Counter([ent[1] for ent in all_entities])
    return all_entities, dict(entity_freq)

# ==================== VISUALIZATION FUNCTIONS ====================

def create_visualizations(data):
    """Create all visualizations and return as base64 encoded images"""
    images = {}
    
    # 1. Word Frequency
    fig, ax = plt.subplots(figsize=(12, 6))
    words = [w[0] for w in data['top_words_freq'][:15]]
    freqs = [w[1] for w in data['top_words_freq'][:15]]
    ax.barh(words, freqs, color='skyblue', edgecolor='navy')
    ax.set_xlabel('Frekuensi', fontweight='bold')
    ax.set_title('Top 15 Kata Paling Sering', fontweight='bold', fontsize=14)
    ax.invert_yaxis()
    plt.tight_layout()
    images['word_freq'] = fig_to_base64(fig)
    plt.close()
    
    # 2. TF-IDF
    fig, ax = plt.subplots(figsize=(12, 6))
    words = [w[0] for w in data['top_tfidf'][:15]]
    scores = [w[1] for w in data['top_tfidf'][:15]]
    ax.barh(words, scores, color='coral', edgecolor='darkred')
    ax.set_xlabel('TF-IDF Score', fontweight='bold')
    ax.set_title('Top 15 Kata TF-IDF', fontweight='bold', fontsize=14)
    ax.invert_yaxis()
    plt.tight_layout()
    images['tfidf'] = fig_to_base64(fig)
    plt.close()
    
    # 3. POS Distribution
    fig, ax = plt.subplots(figsize=(10, 6))
    pos_tags = list(data['pos_distribution'].keys())
    pos_counts = list(data['pos_distribution'].values())
    ax.bar(pos_tags, pos_counts, color=plt.cm.Set3(range(len(pos_tags))))
    ax.set_xlabel('POS Tag', fontweight='bold')
    ax.set_ylabel('Jumlah', fontweight='bold')
    ax.set_title('Distribusi POS Tags', fontweight='bold', fontsize=14)
    plt.xticks(rotation=45)
    plt.tight_layout()
    images['pos'] = fig_to_base64(fig)
    plt.close()
    
    # 4. Word Cloud
    all_text = ' '.join([doc for doc in data['cleaned_docs']])
    wordcloud = WordCloud(width=1200, height=600, 
                         background_color='white',
                         colormap='viridis',
                         max_words=100).generate(all_text)
    
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.imshow(wordcloud, interpolation='bilinear')
    ax.axis('off')
    ax.set_title('Word Cloud', fontweight='bold', fontsize=16)
    plt.tight_layout()
    images['wordcloud'] = fig_to_base64(fig)
    plt.close()
    
    return images

def fig_to_base64(fig):
    """Convert matplotlib figure to base64 string"""
    buf = BytesIO()
    fig.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    buf.seek(0)
    img_str = base64.b64encode(buf.read()).decode()
    buf.close()
    return img_str

# ==================== FLASK ROUTES ====================

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/api/process', methods=['POST'])
def process():
    """Process the scraping and analysis"""
    try:
        data = request.json
        keyword = data.get('keyword', '')
        jumlah_artikel = int(data.get('jumlah', 20))
        tahun_mulai = int(data.get('tahunMulai', 0)) if data.get('tahunMulai') else None
        tahun_akhir = int(data.get('tahunAkhir', 0)) if data.get('tahunAkhir') else None
        
        RESULTS['status'] = 'processing'
        RESULTS['progress'] = 0
        
        # Step 1: Scraping (0-30%)
        RESULTS['message'] = 'Memulai scraping...'
        articles = scrape_google_scholar(keyword, jumlah_artikel, tahun_mulai, tahun_akhir)
        
        if not articles:
            return jsonify({'success': False, 'message': 'Tidak ada artikel ditemukan'})
        
        RESULTS['progress'] = 30
        
        # Step 2: Preprocessing (30-50%)
        RESULTS['message'] = 'Preprocessing artikel...'
        cleaned_docs = []
        tokens_list = []
        
        for i, article in enumerate(articles):
            cleaned, tokens = basic_preprocessing(article['abstrak'])
            cleaned_docs.append(cleaned)
            tokens_list.append(tokens)
            article['cleaned'] = cleaned
            article['tokens'] = tokens
            RESULTS['progress'] = 30 + int((i / len(articles)) * 20)
        
        RESULTS['progress'] = 50
        
        # Step 3: Frequency Analysis (50-60%)
        RESULTS['message'] = 'Analisis frekuensi...'
        word_freq, top_words_freq = word_frequency_analysis(tokens_list, top_n=20)
        RESULTS['progress'] = 60
        
        # Step 4: TF-IDF (60-70%)
        RESULTS['message'] = 'Analisis TF-IDF...'
        vectorizer, tfidf_matrix, top_tfidf = tfidf_analysis(cleaned_docs, top_n=15)
        RESULTS['progress'] = 70
        
        # Step 5: Word2Vec (70-80%)
        RESULTS['message'] = 'Training Word2Vec...'
        w2v_model, similar_words = word2vec_training(tokens_list)
        RESULTS['progress'] = 80
        
        # Step 6: POS & NER (80-90%)
        RESULTS['message'] = 'Analisis POS & NER...'
        abstraks = [a['abstrak'] for a in articles]
        pos_tags, pos_distribution = pos_tagging_analysis(abstraks)
        entities, entity_distribution = ner_analysis(abstraks)
        RESULTS['progress'] = 90
        
        # Step 7: Create visualizations (90-100%)
        RESULTS['message'] = 'Membuat visualisasi...'
        visualization_data = {
            'top_words_freq': top_words_freq,
            'top_tfidf': top_tfidf,
            'pos_distribution': pos_distribution,
            'cleaned_docs': cleaned_docs
        }
        images = create_visualizations(visualization_data)
        RESULTS['progress'] = 100
        
        # Prepare final results
        results = {
            'metadata': {
                'keyword': keyword,
                'total_articles': len(articles),
                'tahun_mulai': tahun_mulai,
                'tahun_akhir': tahun_akhir,
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            },
            'statistics': {
                'total_vocabulary': len(word_freq),
                'tfidf_features': len(vectorizer.get_feature_names_out()),
                'word2vec_vocab': len(w2v_model.wv),
                'total_entities': len(entities)
            },
            'frequency': {
                'top_words': top_words_freq
            },
            'tfidf': {
                'top_words': top_tfidf
            },
            'word2vec': {
                'similar_words': similar_words
            },
            'pos': {
                'distribution': pos_distribution
            },
            'ner': {
                'entities': entities[:20],  # Top 20 entities
                'distribution': entity_distribution
            },
            'visualizations': images,
            'articles': articles[:10]  # Preview 10 articles
        }
        
        RESULTS['status'] = 'completed'
        RESULTS['data'] = results
        RESULTS['message'] = 'Proses selesai!'
        
        # Save to JSON
        with open('static/results.json', 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        return jsonify({'success': True, 'data': results})
        
    except Exception as e:
        RESULTS['status'] = 'error'
        RESULTS['message'] = str(e)
        return jsonify({'success': False, 'message': str(e)})

@app.route('/api/status')
def get_status():
    """Get current processing status"""
    return jsonify(RESULTS)

@app.route('/hasil')
def hasil():
    """Results page"""
    return render_template('hasil.html')

if __name__ == '__main__':
    os.makedirs('templates', exist_ok=True)
    os.makedirs('static', exist_ok=True)
    
    print("="*60)
    print("WEB APP TEXT PREPROCESSING")
    print("="*60)
    print("\n✓ Server starting...")
    print("✓ Open browser: http://localhost:5000")
    print("\n Press Ctrl+C to stop\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)