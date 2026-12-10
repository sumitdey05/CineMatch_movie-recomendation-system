import ast
import html
import random
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote_plus

import pandas as pd
import requests
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer

API_KEY = "85c4e58"

st.set_page_config(page_title="CineMatch", page_icon="🎬", layout="wide")

st.markdown("""
<style>
.stApp {background: radial-gradient(circle at 20% 0%, #2a1b4a 0%, #0e0f1a 55%); color: #eee;}
header[data-testid="stHeader"] {background: transparent;}
[data-testid="stSidebar"] {background: #141527; border-right: 1px solid #2c2e48;}
.block-container {max-width: 1250px; padding-top: 3rem;}
.stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label {color: #eee;}
.title {font-size: 3rem; font-weight: 800; line-height: 1.2;
        background: linear-gradient(90deg, #ff4b6e, #ffb347);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;}
.subtitle {color: #a9abc4; margin-bottom: 1.5rem;}
[data-baseweb="select"] > div {background: #191a2b; border-color: #2c2e48;}
[data-baseweb="select"] input, [data-baseweb="select"] div {color: white;}
.stButton button, .stLinkButton a {border: 1px solid #ff4b6e; border-radius: 30px;
                                   background: transparent; color: #ff8fa3;}
.stButton button p, .stLinkButton a p {color: inherit;}
.stButton button:hover, .stLinkButton a:hover {color: white; border-color: transparent;
        background: linear-gradient(90deg, #ff4b6e, #ff8a47);}
.hero {position: relative; overflow: hidden; background: #191a2bcc; border: 1px solid #2c2e48;
       border-radius: 18px; margin: .8rem 0 1rem;}
.backdrop {position: absolute; inset: 0; background-size: cover; background-position: center;
           filter: blur(35px); opacity: .22; transform: scale(1.2);}
.heroin {position: relative; display: flex; gap: 28px; padding: 24px; flex-wrap: wrap;}
.heroin .poster {width: 190px; border-radius: 12px;}
.herotext {flex: 1; min-width: 260px;}
.herotext h1 {font-size: 2.2rem; margin: 0; padding: 0;}
.chip {display: inline-block; background: #23253b; border-radius: 30px; padding: 3px 13px;
       margin: 10px 6px 0 0; font-size: .8rem;}
.gold {color: #ffb347;}
.story {margin: 16px 0 12px; line-height: 1.7; max-width: 750px;}
.credit {font-size: .9rem; color: #a9abc4;}
.poster {aspect-ratio: 2/3; width: 100%; object-fit: cover; display: flex; align-items: center;
         justify-content: center; text-align: center; font-size: 2.5rem; background: #23253b;}
.card {position: relative; background: #191a2b; border: 1px solid #2c2e48; border-radius: 16px;
       overflow: hidden; transition: transform .2s, border-color .2s; margin-bottom: 8px;}
.card:hover {transform: translateY(-6px); border-color: #ff4b6e;}
.info {padding: 12px 14px 14px;}
.name {font-weight: 700; color: white; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
.meta {font-size: .85rem; color: #a9abc4; margin: 4px 0;}
.match {color: #5ee6a0; font-size: .85rem; font-weight: 600;}
.why {font-size: .75rem; color: #a9abc4; height: 4.5em; line-height: 1.5em; overflow: hidden; margin-top: 4px;}
.card a {display: block; text-align: center; border: 1px solid #ff4b6e; border-radius: 20px;
         padding: 5px; margin-top: 10px; color: #ff8fa3 !important; text-decoration: none; font-size: .85rem;}
.card a:hover {background: #ff4b6e; color: white !important;}
[data-testid="stAlertContainer"] {background: #2a2412;}
</style>
""", unsafe_allow_html=True)


# how much each part counts towards the match score (adds up to 1)
WEIGHTS = {"Genres": 0.30, "Themes": 0.25, "Story": 0.20, "Director": 0.15, "Cast": 0.10}


def names(text, limit=None, job=None):
    items = ast.literal_eval(text)
    return [x["name"] for x in items if job is None or x.get("job") == job][:limit]


@st.cache_resource(show_spinner="Building the recommendation model...")
def load_data():
    info = pd.read_csv("tmdb_5000_movies.csv")
    people = pd.read_csv("tmdb_5000_credits.csv").drop(columns="title")
    m = info.merge(people, left_on="id", right_on="movie_id").reset_index(drop=True)
    m["overview"] = m["overview"].fillna("")
    m["year"] = m["release_date"].fillna("").str[:4]
    m["genre_list"] = m["genres"].apply(names)
    m["Genres"] = m["genre_list"]
    m["Themes"] = m["keywords"].apply(names)
    m["Cast"] = m["cast"].apply(names, limit=5)
    m["Director"] = m["crew"].apply(names, job="Director")
    # some titles are shared by two films, so add the year to those
    repeated = m["title"].duplicated(keep=False)
    m.loc[repeated, "title"] = m["title"] + " (" + m["year"] + ")"

    vectors = {}
    for part in ("Genres", "Themes", "Director", "Cast"):
        # each name is one feature; rare names count for more than common ones
        vectors[part] = TfidfVectorizer(analyzer=lambda x: x).fit_transform(m[part])
    vectors["Story"] = TfidfVectorizer(stop_words="english", sublinear_tf=True,
                                       min_df=2).fit_transform(m["overview"])
    return m, vectors


def match_parts(liked):
    """Points each part adds to the match score, for every movie."""
    return pd.DataFrame({
        part: (vectors[part] @ vectors[part][liked].T).toarray().mean(axis=1) * w
        for part, w in WEIGHTS.items()})


def reasons(i, j):
    out = []
    for part, label in (("Director", "Director"), ("Cast", "Stars"),
                        ("Themes", "Themes"), ("Genres", "Genres")):
        shared = [x for x in movies.at[j, part] if x in movies.at[i, part]][:2]
        if shared:
            out.append(f"{label}: {', '.join(shared)}")
    return out[:2] or ["Similar storyline"]


@st.cache_resource
def omdb_store():
    return {}


def fetch_omdb(key):
    title, year = key
    try:
        r = requests.get("https://www.omdbapi.com/",
                         params={"apikey": API_KEY, "t": title, "y": year}, timeout=5)
        data = r.json()
        return data if data.get("Response") == "True" else {}
    except (requests.exceptions.RequestException, ValueError):
        return None  # not saved, so it is tried again next time


def load_omdb(keys):
    """Fetch several movies at the same time."""
    store = omdb_store()
    missing = [k for k in keys if k not in store]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for k, data in zip(missing, pool.map(fetch_omdb, missing)):
            if data is not None:
                store[k] = data
    return [store.get(k, {}) for k in keys]


movies, vectors = load_data()
titles = movies["title"].tolist()


def search_name(i):
    # the original title, without any year added for the dropdown
    return movies.at[i, "original_title"] if movies.at[i, "original_language"] == "en" \
        else movies.at[i, "title"], movies.at[i, "year"]


def poster(data, title):
    url = data.get("Poster", "N/A")
    if url != "N/A":
        return f'<img class="poster" src="{html.escape(url)}">'
    return f'<div class="poster">🎬</div>'


def trailer(title, year):
    return "https://www.youtube.com/results?search_query=" + quote_plus(f"{title} {year} trailer")


def choose(title):
    st.session_state["movie"] = title


def toggle_watch(title):
    saved = st.session_state["watchlist"]
    saved.remove(title) if title in saved else saved.append(title)


st.session_state.setdefault("watchlist", [])
st.session_state.setdefault("movie", titles[0])

# sidebar
with st.sidebar:
    st.header("Filters")
    count = st.slider("Number of suggestions", 5, 20, 10, step=1)
    min_rating = st.slider("Minimum rating", 0.0, 8.0, 0.0, 0.5)
    all_genres = sorted({g for genres in movies["genre_list"] for g in genres})
    wanted = st.multiselect("Genres", all_genres)
    st.header("My watchlist")
    for t in st.session_state["watchlist"]:
        st.button(t, key=f"side_{t}", on_click=choose, args=(t,), width="stretch")
    if not st.session_state["watchlist"]:
        st.caption("Nothing saved yet.")
    else:
        st.download_button("⬇ Download list", "\n".join(st.session_state["watchlist"]),
                           file_name="watchlist.txt", width="stretch")

st.markdown('<div class="title">CineMatch</div><div class="subtitle">Pick a movie you love and find your next watch.</div>', unsafe_allow_html=True)
left, right = st.columns([5, 1], vertical_alignment="bottom")
selected = left.selectbox("Search for a movie you love", titles, key="movie")
right.button("🎲 Surprise me", width="stretch",
             on_click=lambda: choose(random.choice(titles)))

# hero banner
index = movies.index[movies["title"] == selected][0]
row = movies.loc[index]
year = row["year"]
info = load_omdb([search_name(index)])[0]
chips = f'<span class="chip gold">⭐ {row["vote_average"]}/10</span><span class="chip">{year}</span>'
if row["runtime"] > 0:
    chips += f'<span class="chip">{int(row["runtime"])} min</span>'
chips += "".join(f'<span class="chip">{g}</span>' for g in row["genre_list"][:3])
credits = "".join(
    f'<div class="credit"><b>{label}:</b> {html.escape(info[field])}</div>'
    for label, field in (("Director", "Director"), ("Cast", "Actors"))
    if info.get(field, "N/A") != "N/A")
backdrop = ""
if info.get("Poster", "N/A") != "N/A":
    backdrop = f'<div class="backdrop" style="background-image:url(\'{html.escape(info["Poster"])}\')"></div>'
story = row["overview"] if isinstance(row["overview"], str) else ""
st.markdown(
    f'<div class="hero">{backdrop}<div class="heroin"><div>{poster(info, selected)}</div>'
    f'<div class="herotext"><h1>{html.escape(selected)}</h1>{chips}'
    f'<div class="story">{html.escape(story)}</div>{credits}</div></div></div>',
    unsafe_allow_html=True)

b1, b2, _ = st.columns([1, 1, 3])
b1.link_button("▶ Watch trailer", trailer(selected, year), width="stretch")
b2.button("✓ In watchlist" if selected in st.session_state["watchlist"] else "＋ Add to watchlist",
          on_click=toggle_watch, args=(selected,), width="stretch")

# recommendations
others = st.multiselect("🎭 Movie mix: add up to 4 more favourites to blend your taste",
                        [t for t in titles if t != selected], max_selections=4)
liked = [index] + [movies.index[movies["title"] == t][0] for t in others]
parts = match_parts(liked)
picks = []
for i, score in parts.sum(axis=1).sort_values(ascending=False).items():
    d = movies.loc[i]
    if i in liked or d["vote_average"] < min_rating or d["vote_count"] < 20:
        continue
    if wanted and not set(wanted) & set(d["genre_list"]):
        continue
    picks.append((i, min(score, 1.0), d))
    if len(picks) == count:
        break

st.subheader("Your movie mix" if others else "Because you liked " + selected)
tab_cards, tab_why = st.tabs(["🎞️ Recommendations", "📊 Why these movies?"])
if not picks:
    st.info("No movies match these filters. Try removing a genre or lowering the rating.")

with st.spinner("Loading posters..."):
    found = load_omdb([search_name(i) for i, _, _ in picks])

with tab_cards:
    for start in range(0, len(picks), 5):
        for col, (i, score, d), data in zip(st.columns(5), picks[start:start + 5], found[start:start + 5]):
            title, y = d["title"], d["year"]
            text = d["overview"]
            short = text if len(text) <= 150 else text[:150].rsplit(" ", 1)[0] + "..."
            with col:
                why = "<br>".join(html.escape(r) for r in reasons(max(liked, key=lambda k: sum(
                (vectors[p][k] @ vectors[p][i].T).toarray()[0, 0] * w for p, w in WEIGHTS.items())), i))
                st.markdown(
                    f'<div class="card">{poster(data, title)}<div class="info">'
                    f'<div class="name" title="{html.escape(title)}">{html.escape(title)}</div>'
                    f'<div class="meta">{y} • ⭐ {d["vote_average"]}</div>'
                    f'<div class="match">{score:.0%} match</div><div class="why">{why}</div>'
                    f'<a href="{trailer(title, y)}" target="_blank" title="{html.escape(short)}">▶ Trailer</a>'
                    f'</div></div>', unsafe_allow_html=True)
                a, b = st.columns(2)
                a.button("Details", key=f"open_{i}", on_click=choose, args=(title,), width="stretch")
                b.button("✓" if title in st.session_state["watchlist"] else "＋", key=f"save_{i}",
                         on_click=toggle_watch, args=(title,), width="stretch", help="Watchlist")

with tab_why:
    st.caption("Match score points from each part. The maximum is: "
               + ", ".join(f"{k} {v:.0%}" for k, v in WEIGHTS.items()))
    if picks:
        table = pd.DataFrame([{"Movie": d["title"], "Match": score * 100,
                               **(parts.loc[i] * 100).to_dict()} for i, score, d in picks])
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            "Match": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100),
            **{k: st.column_config.NumberColumn(format="%.0f") for k in WEIGHTS}})

if not any(found) and picks:
    st.warning("Posters could not be loaded. Check your internet connection or OMDb key.")