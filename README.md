# Sentiment analysis using NLP

A four-class tweet sentiment classifier. Text is cleaned, stemmed and turned into TF-IDF features, and a scikit-learn model predicts one of four labels. The trained model is served by a FastAPI backend with signup, login and JWT-protected prediction, and a small HTML frontend calls it.

## Classes

The labels come from the `sentiment` column of the training data. `LabelEncoder` assigns them in alphabetical order, and the API returns the integer:

| `prediction` | Label |
|---|---|
| 0 | Irrelevant |
| 1 | Negative |
| 2 | Neutral |
| 3 | Positive |

## Data

`Backend/twitter_training.csv` (74,682 rows) and `Backend/twitter_validation.csv` (1,000 rows) have no header and four columns: id, entity (for example Borderlands, Microsoft), sentiment and tweet text. This layout matches the Kaggle "Twitter Entity Sentiment Analysis" dataset.

In `Backend/proj.ipynb` the two files are concatenated (75,682 rows), rows with missing (NaN) text are dropped and duplicate texts removed, leaving 69,974 rows: 21,258 Negative, 19,200 Positive, 17,213 Neutral, 12,303 Irrelevant.

## Approach

Preprocessing (the same `clean_text` and `apply_stemming` functions are in the notebook and in `Backend/main.py`):

1. Lowercase.
2. Remove @mentions, URLs and #hashtags with regular expressions.
3. Remove punctuation.
4. Remove NLTK English stopwords.
5. Tokenise with NLTK `word_tokenize` and stem each token with `PorterStemmer`.

Features: `TfidfVectorizer(max_features=50000)`, which produced 32,672 features on this data.

Models compared on an 80/20 `train_test_split` (`random_state=42`):

- `LogisticRegression()` (default settings; the notebook shows an lbfgs convergence warning)
- `svm.SVC(kernel='linear')`
- `RandomForestClassifier(n_estimators=100, random_state=42)`

`Backend/model.pkl` holds the `(tfidf, model)` pair pickled right after the logistic regression cell, so the API serves the logistic regression model, not the best-scoring one.

## Results

From the saved outputs in `Backend/proj.ipynb`, on the 20% held-out split (13,995 rows) of the combined, deduplicated training + validation data:

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---|---|---|---|
| Logistic regression (served) | 0.7370 | 0.73 | 0.72 | 0.73 |
| Linear SVM | 0.7907 | 0.79 | 0.78 | 0.78 |
| Random forest | 0.9175 | 0.92 | 0.91 | 0.92 |

The notebook also prints a confusion matrix and per-class report for each model.

Read these numbers with care: the TF-IDF vectoriser is fitted on all rows before the split, and the dataset contains many near-identical rewordings of the same tweet (only exact duplicates are removed), so the test split is not fully independent of training. The random forest score in particular is likely optimistic.

## Architecture

```mermaid
flowchart LR
    FE["Frontend<br/>signup.html / login.html / Index.HTML"] -->|"POST /signup, POST /login"| API["FastAPI<br/>Backend/main.py"]
    FE -->|"POST /predict<br/>Bearer token"| API
    API -->|"store and check users<br/>(bcrypt hashes)"| DB[("MongoDB<br/>sentiment_db.users")]
    API -->|"issue and verify JWT"| AUTH["JWT auth<br/>HS256"]
    API -->|"clean, stem, TF-IDF"| M["model.pkl<br/>TF-IDF + logistic regression"]
    M -->|"prediction 0-3"| API
```

## API

Base URL when run locally: `http://127.0.0.1:8000`.

| Method | Path | Auth | Body | Response |
|---|---|---|---|---|
| POST | `/signup` | none | `{"username": "...", "password": "..."}` | `{"message": "Signup successful"}`, or 400 if the username exists |
| POST | `/login` | none | `{"username": "...", "password": "..."}` | `{"access_token": "...", "token_type": "bearer"}`, or 400 on bad credentials |
| GET | `/me` | Bearer token | none | `{"username": "..."}` |
| POST | `/predict` | Bearer token | `{"text": "..."}` | `{"prediction": 0}` (integer 0-3, see [Classes](#classes)) |

Tokens expire after 30 minutes. `/login` takes a JSON body, not form data.

Example:

```bash
curl -X POST http://127.0.0.1:8000/signup -H "Content-Type: application/json" \
  -d '{"username": "demo", "password": "demo-pass"}'
TOKEN=$(curl -s -X POST http://127.0.0.1:8000/login -H "Content-Type: application/json" \
  -d '{"username": "demo", "password": "demo-pass"}' | python3 -c 'import sys, json; print(json.load(sys.stdin)["access_token"])')
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -H "Authorization: Bearer $TOKEN" -d '{"text": "The new update is great"}'
```

## Setup

Requirements: Python 3.11 (3.8–3.12 work; `model.pkl` needs scikit-learn 1.3.2, which has no wheels for newer Pythons) and a running MongoDB instance.

```bash
cd Backend
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`model.pkl` was pickled with scikit-learn 1.3.2, which `requirements.txt` pins. Other versions warn and may fail to load it.

Download the NLTK data the API uses (stopwords and the punkt tokenizer; recent NLTK versions also need `punkt_tab`):

```bash
python -m nltk.downloader stopwords punkt punkt_tab
```

Start MongoDB locally (default `mongodb://localhost:27017/`), then set the environment variables. See [.env.example](.env.example). `main.py` reads them from the process environment; it does not load a `.env` file itself.

| Variable | Default | Purpose |
|---|---|---|
| `SECRET_KEY` | required, at least 32 characters (the app refuses to start without it) | Signs JWTs |
| `MONGO_URL` | `mongodb://localhost:27017/` | MongoDB connection string |

```bash
export SECRET_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')"
export MONGO_URL="mongodb://localhost:27017/"
uvicorn main:app --reload
```

Run uvicorn from inside `Backend/`, because `main.py` opens `model.pkl` by relative path. Interactive docs are at `http://127.0.0.1:8000/docs`.

## Frontend usage

The pages in [frontend/](frontend/) use Tailwind from a CDN and call the API at `http://127.0.0.1:8000`.

1. Open `frontend/signup.html` in a browser and create an account.
2. Log in on `frontend/login.html`. The token is stored in `localStorage`.
3. Open `frontend/Index.HTML`, enter text and submit. The page shows an image for the predicted class.

## Screenshots

Result images shown by the frontend for each class:

| Positive | Negative | Neutral | Irrelevant |
|---|---|---|---|
| ![Positive](images/Positive.png) | ![Negative](images/negative.png) | ![Neutral](images/neutral.png) | ![Irrelevant](images/irrelevant.png) |

## Project structure

```
.
├── Backend/
│   ├── main.py                  FastAPI app: auth, MongoDB, prediction
│   ├── proj.ipynb               Training and evaluation notebook
│   ├── model.pkl                Pickled (TfidfVectorizer, LogisticRegression)
│   ├── requirements.txt
│   ├── twitter_training.csv
│   └── twitter_validation.csv
├── frontend/                    Index.HTML, login.html, signup.html, style.cc
├── images/                      Result images per class
├── Index.HTML, login.html, signup.html, style.cc   Copies of the frontend files
├── .env.example
└── LICENSE
```

## Limitations

- The served model is logistic regression (73.7% accuracy on the notebook split), not the higher-scoring SVM or random forest.
- Evaluation is optimistic: TF-IDF is fitted before the split, and near-duplicate tweets can land in both train and test.
- `main.py` appends a hard-coded NLTK path (`/Users/nilay/nltk_data`); elsewhere NLTK falls back to its default search paths.
- CORS allows all origins, and the frontend hard-codes `http://127.0.0.1:8000`.
- On case-sensitive file systems some frontend paths do not match the files: the login page redirects to `index.html` (file is `Index.HTML`), the Positive image is referenced as `images/positive.png` (file is `Positive.png`), and the images the pages load from `images/` sit in the repo root `images/` and in a `frontend /images/` folder (with a trailing space), not in `frontend/images/`.
- The notebook loads the training CSV from an absolute local path and must be edited to rerun.
- No tests.

## License

The code is MIT licensed. See [LICENSE](LICENSE).

The tweet data in `Backend/twitter_training.csv` and `Backend/twitter_validation.csv` is not covered by that license. It comes from the Kaggle "Twitter Entity Sentiment Analysis" dataset and stays under that dataset's own terms and X's terms for tweet content.
