# 🎬 CineMatch: Movie Recommendation System

A content-based movie recommender built with Python and Streamlit. Pick a movie you like and CineMatch suggests similar ones, complete with a match breakdown and reason for each pick.

🔗 **Live Demo:** [Launch CineMatch on Streamlit](https://cinematchmovie-recomendation-system-37dyaphy3juh8crujg6qke.streamlit.app/)

## 🚀 Features

* **Multi-attribute recommendations:** Matches movies across genres, themes, story, director, and cast
* **Transparent match scores:** Displays a match score and reason breakdown for every recommendation
* **Movie mix:** Blend up to five favorite movies into a combined recommendation profile
* **Interactive filters:** Narrow results by rating and genre
* **Downloadable watchlist:** Save picks and export your watchlist
* **Media & links:** Shows movie posters and trailer search links
* **Dark UI:** Card-based interface built for browsing

## 🧠 How It Works

CineMatch computes TF-IDF representations and cosine similarity separately for each metadata field, then combines them using weighted scores:

| Attribute | Weight |
| --- | --- |
| Genres | 30% |
| Themes (keywords) | 25% |
| Story (overview) | 20% |
| Director | 15% |
| Cast | 10% |

> **Note:** The match score measures content similarity between movies, not predictive accuracy or user rating probability.

## 🛠️ Technologies Used

* **Python** & **Pandas** — Data loading, parsing, and preprocessing
* **Scikit-learn** — TF-IDF vectorization and cosine similarity scoring
* **Streamlit** — Interactive web app and dark card UI
* **OMDb API** — Poster retrieval and metadata enrichment
* **TMDB 5000 Dataset** — Source movie and credits data (`tmdb_5000_movies.csv`, `tmdb_5000_credits.csv`)

## 📂 Project Structure

```text
CineMatch/
├── streamlit_app.py
├── tmdb_5000_movies.csv
├── tmdb_5000_credits.csv
├── requirements.txt
├── run.bat
└── README.md

```

## ⚙️ Installation

1. **Clone the repository:**

```bash
git clone https://github.com/sumitdey05/CineMatch-app.git
cd CineMatch-app

```

2. **Install dependencies:**

```bash
pip install -r requirements.txt

```

3. **Configure your OMDb API key:**

Get a free API key from [OMDb](https://www.omdbapi.com/apikey.aspx) and create `.streamlit/secrets.toml`:

```toml
OMDB_API_KEY = "your_omdb_api_key_here"

```

4. **Run the app:**

```bash
streamlit run streamlit_app.py

```

Or run `run.bat` on Windows.

## 🤝 Connect With Me

**Sumit Dey**

* 🌐 **Live App:** [cinematchmovie-recomendation-system-37dyaphy3juh8crujg6qke.streamlit.app](https://cinematchmovie-recomendation-system-37dyaphy3juh8crujg6qke.streamlit.app/)
* 📌 **LinkedIn:** [linkedin.com/in/sumit-dey-3686842a3](https://www.linkedin.com/in/sumit-dey-3686842a3)
* 💼 **GitHub:** [github.com/sumitdey05](https://www.google.com/search?q=https%3A%2F%2Fgithub.com%2Fsumitdey05)
