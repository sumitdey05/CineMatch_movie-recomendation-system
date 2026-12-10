# 🎬 CineMatch: Movie Recommendation System

A content-based movie recommender built with Python and Streamlit. Pick a movie you like and CineMatch suggests similar ones, with the reason for each pick.

## 🚀 Features

* Recommendations from genres, themes, story, director and cast
* Match score with a breakdown for every suggestion
* Movie mix: blend up to five favourites
* Filters by rating and genre
* Watchlist you can download
* Movie posters and trailer search links
* Dark, card-based interface

## 🧠 How It Works

Each part of two movies is compared using TF-IDF and cosine similarity, then weighted:

| Part | Weight |
|---|---|
| Genres | 30% |
| Themes (keywords) | 25% |
| Story (overview) | 20% |
| Director | 15% |
| Cast | 10% |

The match score shows how much two movies have in common. It is not a measure of accuracy.

## 🛠️ Technologies Used

Python, Pandas, Scikit-learn, Streamlit, OMDb API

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

1. Clone the repository:

```bash
git clone https://github.com/sumitdey05/CineMatch-app.git
cd CineMatch-app
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Get a free key from [OMDb](https://www.omdbapi.com/apikey.aspx) and create `.streamlit/secrets.toml`:

```toml
OMDB_API_KEY = "your_key"
```

4. Run the app:

```bash
streamlit run streamlit_app.py
```

## 🙏 Credits

Built on the [Movie Recommendation System](https://github.com/roshanchourasia001/movie-recomendations-system) by Roshan Chourasia. This version adds weighted matching, score explanations, movie mix, filters, a watchlist, a new interface and OMDb posters.

Movie data: TMDB 5000 dataset.

## 🤝 Connect With Me

**Sumit Dey**

📌 LinkedIn: [www.linkedin.com/in/sumit-dey-3686842a3](https://www.linkedin.com/in/sumit-dey-3686842a3)

💼 GitHub: [github.com/sumitdey05](https://github.com/sumitdey05)
