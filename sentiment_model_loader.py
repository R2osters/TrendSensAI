"""
Chargeur du modele de sentiment Reddit DJIA.
=============================================

Charge le modele FinBERT fine-tune, collecte les posts Reddit,
analyse le sentiment et produit un signal calibre.

Usage:
    from sentiment_model_loader import SentimentModel

    model = SentimentModel()

    # Signal rapide (dernier cache)
    signal = model.get_cached_signal()

    # Nouveau signal (collecte Reddit + analyse + calibration)
    signal = model.run()

    # Analyse de textes custom
    results = model.analyze(["Dow Jones surges 500 points", "Market crash fears grow"])

    # Score agrege
    agg = model.aggregate(results)
"""

import hashlib
import json
import logging
import os
import re
import sqlite3
import time
import warnings
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta, timezone
from typing import Optional

import numpy as np
import pandas as pd
import requests as http_requests
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

# =====================================================================
# CONFIGURATION
# =====================================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_DIR = os.path.join(BASE_DIR, 'models', 'finbert_djia_finetuned', 'best')
DEFAULT_DATA_DIR = os.path.join(BASE_DIR, 'data', 'reddit_sentiment')
DEFAULT_DB_FILE = os.path.join(DEFAULT_DATA_DIR, 'reddit.db')

FRED_API_KEY = os.environ.get("FRED_API_KEY", "")
LABEL_MAP = {0: 'negative', 1: 'neutral', 2: 'positive'}

SUBREDDITS = ['wallstreetbets', 'stocks', 'investing', 'StockMarket', 'finance']
SUB_RELIABILITY = {
    'investing': 1.0,
    'stocks': 0.9,
    'StockMarket': 0.85,
    'finance': 0.8,
    'wallstreetbets': 0.5,
}

DJIA_COMPANIES = {
    'AAPL': 'Apple',      'AMGN': 'Amgen',         'AXP': 'American Express',
    'BA': 'Boeing',       'CAT': 'Caterpillar',     'CRM': 'Salesforce',
    'CSCO': 'Cisco',      'CVX': 'Chevron',         'DIS': 'Disney',
    'DOW': 'Dow Inc',     'GS': 'Goldman Sachs',    'HD': 'Home Depot',
    'HON': 'Honeywell',   'IBM': 'IBM',             'INTC': 'Intel',
    'JNJ': 'Johnson Johnson', 'JPM': 'JPMorgan',    'KO': 'Coca-Cola',
    'MCD': 'McDonalds',   'MMM': '3M',              'MRK': 'Merck',
    'MSFT': 'Microsoft',  'NKE': 'Nike',            'PG': 'Procter Gamble',
    'TRV': 'Travelers',   'UNH': 'UnitedHealth',    'V': 'Visa',
    'VZ': 'Verizon',      'WBA': 'Walgreens',       'WMT': 'Walmart',
}

HEADERS = {'User-Agent': 'DJIA-Sentiment-Research/1.0 (academic research)'}
DELAY_BETWEEN_REQUESTS = 2


# =====================================================================
# DATA CLASSES
# =====================================================================

@dataclass
class SentimentResult:
    label: str
    score: float
    proba_positive: float
    proba_neutral: float
    proba_negative: float
    sentiment_score: float  # positive - negative, range [-1, +1]


@dataclass
class SentimentSignal:
    generated_at: str
    source: str
    djia_last_close: float
    djia_5d_return: float
    direction: str            # HAUSSIER / BAISSIER / NEUTRE
    calibrated_score: float   # [-1, +1]
    raw_score: float
    concordant_with_djia: bool
    n_posts: int
    n_subreddits: int
    by_category: dict
    by_subreddit: dict

    def to_dict(self):
        return {
            'generated_at': self.generated_at,
            'source': self.source,
            'djia_last_close': self.djia_last_close,
            'djia_5d_return': self.djia_5d_return,
            'sentiment': {
                'direction': self.direction,
                'calibrated_score': self.calibrated_score,
                'raw_score': self.raw_score,
                'concordant_with_djia': self.concordant_with_djia,
            },
            'by_category': self.by_category,
            'by_subreddit': self.by_subreddit,
            'meta': {
                'n_posts': self.n_posts,
                'n_subreddits': self.n_subreddits,
                'model': 'FinBERT fine-tuned DJIA',
                'calibration': 'FRED DJIA + engagement + subreddit reliability',
            },
        }

    def to_json(self, path=None):
        d = self.to_dict()
        if path:
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(d, f, ensure_ascii=False, indent=2)
        return json.dumps(d, ensure_ascii=False, indent=2)


# =====================================================================
# COLLECTEUR REDDIT
# =====================================================================

class RedditCollector:
    """Collecte les posts Reddit via l'API JSON publique."""

    BASE_URL = 'https://www.reddit.com'

    def __init__(self, db_file=DEFAULT_DB_FILE):
        self.db_file = db_file
        self.session = http_requests.Session()
        self.session.headers.update(HEADERS)
        self._init_db()

    def _init_db(self):
        os.makedirs(os.path.dirname(self.db_file), exist_ok=True)
        conn = sqlite3.connect(self.db_file)
        conn.execute('PRAGMA journal_mode=WAL')
        conn.execute("""
            CREATE TABLE IF NOT EXISTS posts (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                selftext TEXT,
                subreddit TEXT,
                author TEXT,
                score INTEGER,
                upvote_ratio REAL,
                num_comments INTEGER,
                created_utc REAL,
                url TEXT,
                query TEXT,
                query_label TEXT,
                collected_at TEXT NOT NULL,
                sentiment_label TEXT,
                sentiment_score REAL,
                sentiment_positive REAL,
                sentiment_negative REAL,
                sentiment_neutral REAL
            )
        """)
        conn.execute('CREATE INDEX IF NOT EXISTS idx_sub ON posts(subreddit)')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_created ON posts(created_utc)')
        conn.commit()
        conn.close()

    def _fetch_json(self, url, params=None):
        try:
            resp = self.session.get(url, params=params, timeout=15)
            if resp.status_code == 429:
                wait = int(resp.headers.get('Retry-After', 10))
                time.sleep(wait)
                resp = self.session.get(url, params=params, timeout=15)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            logger.warning(f'Fetch failed {url}: {e}')
            return None

    def _parse_post(self, post_data, query, label):
        d = post_data.get('data', {})
        title = d.get('title', '')
        if not title:
            return None
        selftext = d.get('selftext', '') or ''
        if selftext in ('[removed]', '[deleted]'):
            selftext = ''
        return {
            'id': d.get('id', hashlib.md5(title.encode()).hexdigest()[:12]),
            'title': title,
            'selftext': selftext[:1000],
            'subreddit': d.get('subreddit', ''),
            'author': d.get('author', ''),
            'score': d.get('score', 0),
            'upvote_ratio': d.get('upvote_ratio', 0),
            'num_comments': d.get('num_comments', 0),
            'created_utc': d.get('created_utc', 0),
            'url': f"https://reddit.com{d.get('permalink', '')}",
            'query': query,
            'query_label': label,
            'collected_at': datetime.now(timezone.utc).isoformat(),
        }

    def _fetch_listing(self, url, params, query, label):
        data = self._fetch_json(url, params=params)
        if not data:
            return []
        posts = []
        for child in data.get('data', {}).get('children', []):
            p = self._parse_post(child, query, label)
            if p:
                posts.append(p)
        return posts

    def collect_all(self):
        """Collecte complete: hot + new + recherche par ticker."""
        all_posts = []
        search_queries = []
        for ticker, name in DJIA_COMPANIES.items():
            search_queries.append({'query': ticker, 'label': ticker})
        search_queries += [
            {'query': 'DJIA', 'label': 'DJIA'},
            {'query': 'Dow Jones', 'label': 'DJIA'},
            {'query': 'stock market', 'label': 'MARKET'},
            {'query': 'market crash', 'label': 'MARKET'},
            {'query': 'market rally', 'label': 'MARKET'},
            {'query': 'bull market', 'label': 'MARKET'},
            {'query': 'bear market', 'label': 'MARKET'},
        ]

        print('  Collecte hot & new...')
        for sub in SUBREDDITS:
            for sort in ['hot', 'new']:
                url = f'{self.BASE_URL}/r/{sub}/{sort}.json'
                posts = self._fetch_listing(url, {'limit': 50, 'raw_json': 1},
                                            f'r/{sub}/{sort}', 'MARKET')
                all_posts.extend(posts)
                time.sleep(DELAY_BETWEEN_REQUESTS)

        print(f'  Recherche {len(search_queries)} queries...')
        for i, q in enumerate(search_queries):
            for sub in SUBREDDITS[:3]:
                url = f'{self.BASE_URL}/r/{sub}/search.json'
                params = {'q': q['query'], 'restrict_sr': 'on', 'sort': 'new',
                          't': 'week', 'limit': 15, 'raw_json': 1}
                posts = self._fetch_listing(url, params, q['query'], q['label'])
                all_posts.extend(posts)
                time.sleep(DELAY_BETWEEN_REQUESTS)

        # Deduplication
        seen = set()
        unique = []
        for p in all_posts:
            if p['id'] not in seen:
                seen.add(p['id'])
                unique.append(p)

        self._save_posts(unique)
        print(f'  {len(unique)} posts uniques collectes')
        return unique

    def _save_posts(self, posts):
        if not posts:
            return
        conn = sqlite3.connect(self.db_file)
        conn.execute('PRAGMA journal_mode=WAL')
        conn.executemany(
            """INSERT OR IGNORE INTO posts
            (id,title,selftext,subreddit,author,score,upvote_ratio,num_comments,
             created_utc,url,query,query_label,collected_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            [(p['id'], p['title'], p['selftext'], p['subreddit'], p['author'],
              p['score'], p['upvote_ratio'], p['num_comments'], p['created_utc'],
              p['url'], p['query'], p['query_label'], p['collected_at']) for p in posts],
        )
        conn.commit()
        conn.close()


# =====================================================================
# CLASSE PRINCIPALE
# =====================================================================

class SentimentModel:
    """
    Modele de sentiment Reddit DJIA.

    Charge FinBERT fine-tune, collecte Reddit, analyse et calibre le signal.

    Parametres
    ----------
    model_dir : str
        Chemin vers le modele FinBERT fine-tune.
    data_dir : str
        Chemin vers le dossier de donnees Reddit.
    fred_api_key : str
        Cle API FRED pour la calibration.
    """

    def __init__(self, model_dir=DEFAULT_MODEL_DIR, data_dir=DEFAULT_DATA_DIR,
                 fred_api_key=FRED_API_KEY):
        self.model_dir = model_dir
        self.data_dir = data_dir
        self.fred_api_key = fred_api_key
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        os.makedirs(data_dir, exist_ok=True)

        # Charger FinBERT
        print(f'Chargement FinBERT depuis {model_dir}...')
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.to(self.device).eval()
        self.use_amp = self.device == 'cuda'

        # Collecteur Reddit
        db_file = os.path.join(data_dir, 'reddit.db')
        self.collector = RedditCollector(db_file=db_file)

        print(f'  Device     : {self.device}')
        print(f'  Data dir   : {data_dir}')
        print(f'  Modele OK')

    # -----------------------------------------------------------------
    # Analyse de textes
    # -----------------------------------------------------------------

    def analyze(self, texts, batch_size=64):
        """
        Analyse le sentiment d'une liste de textes.

        Retourne une liste de SentimentResult.
        """
        if isinstance(texts, str):
            texts = [texts]

        results = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            inputs = self.tokenizer(
                batch, return_tensors='pt', truncation=True,
                max_length=512, padding=True
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad(), torch.amp.autocast(self.device, enabled=self.use_amp):
                probs = F.softmax(self.model(**inputs).logits, dim=-1)

            for j in range(len(batch)):
                p = probs[j]
                idx = p.argmax().item()
                pos = p[2].item()
                neg = p[0].item()
                results.append(SentimentResult(
                    label=LABEL_MAP[idx],
                    score=p[idx].item(),
                    proba_positive=pos,
                    proba_neutral=p[1].item(),
                    proba_negative=neg,
                    sentiment_score=pos - neg,
                ))

        return results

    # -----------------------------------------------------------------
    # Agregation
    # -----------------------------------------------------------------

    @staticmethod
    def aggregate(results):
        """
        Calcule un score agrege a partir d'une liste de SentimentResult.

        Retourne un dict avec mean_score, weighted_score, ratios, etc.
        """
        if not results:
            return {'mean_score': 0.0, 'weighted_score': 0.0,
                    'positive_ratio': 0.0, 'negative_ratio': 0.0,
                    'neutral_ratio': 0.0, 'total_count': 0}

        scores = [r.sentiment_score for r in results]
        confidences = [r.score for r in results]
        labels = [r.label for r in results]
        total = len(results)

        weighted = sum(s * c for s, c in zip(scores, confidences))
        total_conf = sum(confidences)

        return {
            'mean_score': float(np.mean(scores)),
            'weighted_score': float(weighted / total_conf) if total_conf > 0 else 0.0,
            'positive_ratio': labels.count('positive') / total,
            'negative_ratio': labels.count('negative') / total,
            'neutral_ratio': labels.count('neutral') / total,
            'total_count': total,
            'label_counts': {
                'positive': labels.count('positive'),
                'negative': labels.count('negative'),
                'neutral': labels.count('neutral'),
            },
        }

    # -----------------------------------------------------------------
    # Signal cache
    # -----------------------------------------------------------------

    def get_cached_signal(self):
        """Retourne le dernier signal JSON sauvegarde."""
        path = os.path.join(self.data_dir, 'reddit_sentiment_latest.json')
        if not os.path.exists(path):
            raise FileNotFoundError(f'Pas de signal cache dans {path}')
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)

    # -----------------------------------------------------------------
    # Pipeline complet
    # -----------------------------------------------------------------

    def run(self, save=True):
        """
        Execute le pipeline complet :
          1. Collecte Reddit
          2. Analyse sentiment FinBERT
          3. Calibration vs DJIA (FRED)
          4. Export signal

        Retourne un SentimentSignal.
        """
        print('=' * 60)
        print('  PIPELINE SENTIMENT REDDIT DJIA')
        print('=' * 60)

        # 1. Collecte
        print('\n[1/4] Collecte Reddit...')
        posts = self.collector.collect_all()
        if not posts:
            raise RuntimeError('Aucun post collecte depuis Reddit')

        # 2. Analyse sentiment
        print(f'\n[2/4] Analyse FinBERT ({len(posts)} posts)...')
        texts = [p['title'] + ('. ' + p['selftext'][:300] if p.get('selftext') else '')
                 for p in posts]
        results = self.analyze(texts)

        # 3. Calibration
        print('\n[3/4] Calibration vs DJIA (FRED)...')
        signal = self._calibrate(posts, results)

        # 4. Sauvegarde
        if save:
            print('\n[4/4] Sauvegarde...')
            self._save_signal(signal, posts, results)

        self._print_summary(signal)
        return signal

    # -----------------------------------------------------------------
    # Calibration interne
    # -----------------------------------------------------------------

    def _calibrate(self, posts, results):
        """Calibre le sentiment Reddit vs DJIA reel (FRED)."""
        # DJIA depuis FRED
        djia = self._fetch_djia()
        djia_5d_return = djia['return_1d'].tail(5).mean()
        djia_pos_days = (djia['direction'].tail(5) == 1).sum()
        djia_signal = 1 if djia_5d_return > 0.001 else (-1 if djia_5d_return < -0.001 else 0)

        # Construire DataFrame sentiment
        smap = {'positive': 1, 'neutral': 0, 'negative': -1}
        rows = []
        for p, r in zip(posts, results):
            rows.append({
                'id': p['id'],
                'subreddit': p['subreddit'],
                'score': p['score'],
                'num_comments': p['num_comments'],
                'query_label': p['query_label'],
                'sentiment_label': r.label,
                'sentiment_score': r.score,
                'sentiment_num': smap[r.label],
                'weighted_sentiment': smap[r.label] * r.score,
                'proba_positive': r.proba_positive,
                'proba_negative': r.proba_negative,
            })

        sent_df = pd.DataFrame(rows)

        # Ponderations
        sent_df['engagement_weight'] = (
            np.log1p(sent_df['score'].clip(lower=0)) + np.log1p(sent_df['num_comments'])
        )
        max_ew = sent_df['engagement_weight'].max()
        if max_ew > 0:
            sent_df['engagement_weight'] /= max_ew

        sent_df['sub_weight'] = sent_df['subreddit'].map(SUB_RELIABILITY).fillna(0.5)
        sent_df['final_sentiment'] = (
            sent_df['weighted_sentiment'] * sent_df['engagement_weight'] * sent_df['sub_weight']
        )

        total_w = (sent_df['engagement_weight'] * sent_df['sub_weight']).sum()
        calibrated_score = sent_df['final_sentiment'].sum() / total_w if total_w > 0 else 0
        raw_score = sent_df['weighted_sentiment'].mean()

        sent_signal = 1 if raw_score > 0.05 else (-1 if raw_score < -0.05 else 0)
        concordant = (djia_signal == sent_signal) or djia_signal == 0

        if calibrated_score > 0.05:
            direction = 'HAUSSIER'
        elif calibrated_score < -0.05:
            direction = 'BAISSIER'
        else:
            direction = 'NEUTRE'

        # Par categorie
        by_category = {}
        for label, grp in sent_df.groupby('query_label'):
            w = (grp['engagement_weight'] * grp['sub_weight']).sum()
            by_category[label] = {
                'score': float(grp['final_sentiment'].sum() / w) if w > 0 else 0,
                'count': int(len(grp)),
                'positive_pct': float((grp['sentiment_label'] == 'positive').mean()),
                'negative_pct': float((grp['sentiment_label'] == 'negative').mean()),
            }

        # Par subreddit
        by_subreddit = {}
        for sub, grp in sent_df.groupby('subreddit'):
            by_subreddit[sub] = float(grp['weighted_sentiment'].mean())

        return SentimentSignal(
            generated_at=datetime.now().isoformat(),
            source='reddit',
            djia_last_close=float(djia['close'].iloc[-1]),
            djia_5d_return=float(djia_5d_return),
            direction=direction,
            calibrated_score=float(calibrated_score),
            raw_score=float(raw_score),
            concordant_with_djia=bool(concordant),
            n_posts=len(posts),
            n_subreddits=len(set(p['subreddit'] for p in posts)),
            by_category=by_category,
            by_subreddit=by_subreddit,
        )

    def _fetch_djia(self):
        """Recupere les prix DJIA depuis FRED."""
        resp = http_requests.get(
            'https://api.stlouisfed.org/fred/series/observations',
            params={
                'series_id': 'DJIA',
                'api_key': self.fred_api_key,
                'observation_start': (datetime.now() - timedelta(days=30)).strftime('%Y-%m-%d'),
                'observation_end': datetime.now().strftime('%Y-%m-%d'),
                'file_type': 'json',
            },
            timeout=30,
        )
        resp.raise_for_status()

        records = [{'date': o['date'], 'close': float(o['value'])}
                   for o in resp.json()['observations'] if o['value'] != '.']
        djia = pd.DataFrame(records)
        djia['date'] = pd.to_datetime(djia['date'])
        djia = djia.set_index('date').sort_index()
        djia['return_1d'] = djia['close'].pct_change()
        djia['direction'] = (djia['return_1d'] > 0).astype(int)
        return djia

    # -----------------------------------------------------------------
    # Sauvegarde
    # -----------------------------------------------------------------

    def _save_signal(self, signal, posts, results):
        """Sauvegarde le signal et les donnees."""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

        # Signal JSON
        signal.to_json(os.path.join(self.data_dir, f'reddit_sentiment_{timestamp}.json'))
        signal.to_json(os.path.join(self.data_dir, 'reddit_sentiment_latest.json'))

        # CSV des posts
        rows = []
        for p, r in zip(posts, results):
            rows.append({
                'id': p['id'],
                'title': p['title'],
                'subreddit': p['subreddit'],
                'score': p['score'],
                'num_comments': p['num_comments'],
                'query_label': p['query_label'],
                'sentiment_label': r.label,
                'sentiment_score': r.score,
                'proba_positive': r.proba_positive,
                'proba_negative': r.proba_negative,
                'proba_neutral': r.proba_neutral,
            })
        pd.DataFrame(rows).to_csv(
            os.path.join(self.data_dir, f'reddit_posts_{timestamp}.csv'),
            index=False, encoding='utf-8'
        )
        print(f'  Signal et CSV sauvegardes dans {self.data_dir}/')

    def _print_summary(self, signal):
        """Affiche le resume du signal."""
        print(f'\n{"=" * 60}')
        print(f'  SIGNAL SENTIMENT REDDIT DJIA')
        print(f'{"=" * 60}')
        print(f'  DJIA            : {signal.djia_last_close:,.0f} $ ({signal.djia_5d_return*100:+.2f}%/5j)')
        print(f'  Direction       : {signal.direction}')
        print(f'  Score calibre   : {signal.calibrated_score:+.3f}')
        print(f'  Score brut      : {signal.raw_score:+.3f}')
        print(f'  Concordant DJIA : {"OUI" if signal.concordant_with_djia else "NON"}')
        print(f'  Posts analyses  : {signal.n_posts}')
        print(f'  Subreddits      : {signal.n_subreddits}')
        print(f'{"=" * 60}')

    # -----------------------------------------------------------------
    # Representation
    # -----------------------------------------------------------------

    def __repr__(self):
        return f'SentimentModel(model={self.model_dir}, device={self.device})'


# =====================================================================
# POINT D'ENTREE
# =====================================================================

if __name__ == '__main__':
    model = SentimentModel()

    # Test rapide sur des textes
    print('\n--- Test rapide ---')
    test_texts = [
        'Dow Jones surges 500 points on strong earnings',
        'Market crashes as recession fears intensify',
        'Federal Reserve holds rates steady, markets wait',
    ]
    results = model.analyze(test_texts)
    for text, r in zip(test_texts, results):
        print(f'  [{r.label:>8}] ({r.sentiment_score:+.3f}) {text}')

    agg = model.aggregate(results)
    print(f'\n  Score agrege: {agg["weighted_score"]:+.3f}')

    # Pipeline complet
    print('\n--- Pipeline complet ---')
    signal = model.run()
