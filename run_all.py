"""
run_all.py  -  UK Immigration Sentiment & Reform UK Analysis (GDELT only)

    python run_all.py --demo          # synthetic data, no internet
    python run_all.py                 # live GDELT collection
    python run_all.py --skip-collect  # skip collection, re-run analysis

Outputs:
    outputs/figures/   PNG charts
    outputs/tables/    CSV results
"""

import os, sys, re, time, warnings, argparse, datetime, requests
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

warnings.filterwarnings('ignore')

#Directories
for d in ["data/raw","data/processed","data/external","outputs/figures","outputs/tables"]:
    os.makedirs(d, exist_ok=True)

# Consts
START_DATE = datetime.datetime(2018, 1, 1)
END_DATE   = datetime.datetime(2024, 12, 31)

IMMIGRATION_KEYWORDS = [
    "immigration","immigrant","asylum","refugee","migrant",
    "small boats","channel crossing","illegal","net migration",
    "reform uk","farage","rwanda","deportation","border"
]

# Framing terms
HOSTILE_TERMS = [
    "illegal","invasion","flood","swarm","criminal","burden",
    "drain","threat","uncontrolled","crisis","chaos","wave",
    "surge","overwhelm","overcrowded","deport","deportation",
    "clampdown","crackdown","restrict","ban","halt","stop",
    "invasion","breach","control","firm","tough","hard",
    "stop the boats","send them back","open borders",
    "net migration","border control","mass immigration",
    "illegal migrant","illegal immigrant","illegal crossing"
]

SYMPATHETIC_TERMS = [
    "refugee","fleeing","persecution","humanitarian","vulnerable",
    "welcome","sanctuary","dignity","asylum","safe","support",
    "compassion","protect","protection","resettle","legal",
    "integration","community","rights","appeal","claim",
    "human right","asylum seeker","safe passage","safe route",
    "family reunion","child refugee","unaccompanied child"
]

KEY_EVENTS = {
    "2019-04-01": "Brexit Party formed",
    "2019-12-12": "2019 GE",
    "2020-01-31": "Brexit day",
    "2021-01-01": "Reform UK formed",
    "2022-06-01": "Rwanda policy",
    "2023-07-01": "Illegal Migration Act",
    "2024-07-04": "2024 GE",
}

PALETTE = {
    "gdelt":      "#1565C0",
    "negative":   "#D32F2F",
    "positive":   "#388E3C",
    "hostile":    "#B71C1C",
    "sympathetic":"#1A237E",
    "pre":        "#78909C",
    "transition": "#FFA726",
    "reform_era": "#EF5350",
    "reform":     "#00A86B",
}

plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "font.size":         10,
    "axes.titlesize":    12,
    "axes.labelsize":    10,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "figure.dpi":        120,
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
})

# Helper functions

def banner(msg):
    print("\n" + "."*60)
    print(f"  {msg}")
    print("."*60)

def assign_period(date):
    d = pd.Timestamp(date)
    if d < pd.Timestamp("2019-04-01"): return "pre_brexit_party"
    if d < pd.Timestamp("2021-01-01"): return "brexit_party_era"
    return "reform_uk_era"

def clean_text(text):
    if not isinstance(text, str): return ""
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^\w\s\'-]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.lower().strip()

def is_relevant(text):
    t = text.lower()
    return any(kw in t for kw in IMMIGRATION_KEYWORDS)

def has_reform_mention(text):
    #Returns True if text mentions Reform UK or related political actors.
    if not isinstance(text, str): return False
    t = text.lower()
    # Phrase matches 
    phrases = ["reform uk","reform party","brexit party","nigel farage"]
    words = ["farage","ukip","reform","tice","anderson"]
    return any(p in t for p in phrases) or any(w in t for w in words)

def framing_scores(text):
    #Counts hostile/sympathetic framing terms in text. Uses word-boundary matching for single-word terms to avoid false positives (e.g. 'illegal' matching 'legally').
    import re
    if not isinstance(text, str):
        return 0, 0, 0
    t = text.lower()
    
    h = 0
    for w in HOSTILE_TERMS:
        if " " in w:  # phrase -use substring match
            h += 1 if w in t else 0
        else:          # single word- use word boundary
            h += len(re.findall(r"\b" + re.escape(w) + r"\b", t))
    
    s = 0
    for w in SYMPATHETIC_TERMS:
        if " " in w:
            s += 1 if w in t else 0
        else:
            s += len(re.findall(r"\b" + re.escape(w) + r"\b", t))
    
    r = sum(1 for w in ["reform","farage","ukip","brexit party"] if w in t)
    return h, s, r

def add_event_lines(ax, fontsize=6, alpha=0.3):
    ylim = ax.get_ylim()
    for date_str, label in KEY_EVENTS.items():
        d = pd.Timestamp(date_str)
        ax.axvline(d, color="purple", alpha=alpha, linewidth=0.8, linestyle="--")
        ax.text(d, ylim[1], f" {label}", fontsize=fontsize,
                rotation=40, va="bottom", ha="left", color="purple", alpha=0.65)

def add_period_shading(ax):
    for start, end, color in [
        ("2018-01-01","2019-04-01", PALETTE["pre"]),
        ("2019-04-01","2021-01-01", PALETTE["transition"]),
        ("2021-01-01","2025-01-01", PALETTE["reform_era"]),
    ]:
        ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), alpha=0.05, color=color, zorder=0)

def load_weekly():
    p = "data/processed/weekly_gdelt.csv"
    if not os.path.exists(p): return None
    df = pd.read_csv(p)
    df["week_start"] = pd.to_datetime(df["week_start"])
    return df.sort_values("week_start")

def load_prominence():
    dfs = []
    for path, date_col, rename in [
        ("data/external/google_trends.csv", None,   None),
        ("data/external/wiki_pageviews.csv","date", "week_start"),
    ]:
        if not os.path.exists(path): continue
        if date_col is None:
            df = pd.read_csv(path, index_col=0, parse_dates=True).reset_index()
            df.columns = ["week_start"] + list(df.columns[1:])
        else:
            df = pd.read_csv(path, parse_dates=[date_col]).rename(columns={date_col:"week_start"})
            df = df.set_index("week_start").resample("W").interpolate("linear").reset_index()
        # rename Reform UK column
        rc = [c for c in df.columns if "reform" in c.lower() or "farage" in c.lower()]
        if rc: df["reform_trend"] = df[rc[0]]
        dfs.append(df)

    if not dfs: return pd.DataFrame()
    from functools import reduce
    out = reduce(lambda a,b: a.merge(b, on="week_start", how="outer"), dfs)
    out = out.sort_values("week_start").reset_index(drop=True)
    for col in [c for c in out.columns if c != "week_start"]:
        out[col] = pd.to_numeric(out[col], errors="coerce").ffill().fillna(0)
    # Composite prominence from all numeric columns
    num = [c for c in out.columns if c != "week_start"]
    for col in num:
        mn, mx = out[col].min(), out[col].max()
        if mx > mn: out[f"_n_{col}"] = (out[col]-mn)/(mx-mn)
    norm_cols = [c for c in out.columns if c.startswith("_n_")]
    if norm_cols:
        out["prominence_composite"] = out[norm_cols].mean(axis=1)
        out = out.drop(columns=norm_cols)
    return out

# 1: GDELT Collection
def collect_gdelt():

    #Collects UK immigration news from GDELT.
   
    banner("Step 1: GDELT Data Collection")

    all_articles = []

    #Method 1: GKG direct CSV (no API, no rate limits) 
    print("\nMethod 1-GDELT GKG direct monthly CSV files...")

    base_url = "http://data.gdeltproject.org/gdeltv2/"
    GKG_COLS = [
        "GKGRECORDID","DATE","SourceCollectionIdentifier","SourceCommonName",
        "DocumentIdentifier","Counts","V2Counts","Themes","V2Themes",
        "Locations","V2Locations","Persons","V2Persons","Organizations",
        "V2Organizations","V2Tone","Dates","GCAM","SharingImage",
        "RelatedImages","SocialImageEmbeds","SocialVideoEmbeds","Quotations",
        "AllNames","Amounts","TranslationInfo","Extras"
    ]

    import io, zipfile
    # Sample 1st AND 15th of each month - doubles coverage
    sample_dates = []
    for year in range(2018, 2025):
        for month in range(1, 13):
            sample_dates.append(f"{year}{month:02d}01000000")  # 1st of month
            sample_dates.append(f"{year}{month:02d}15000000")  # 15th of month

    for date_str in sample_dates:
        url = f"{base_url}{date_str}.gkg.csv.zip"
        try:
            r = requests.get(url, timeout=25, stream=True)
            if r.status_code == 200:
                z = zipfile.ZipFile(io.BytesIO(r.content))
                with z.open(z.namelist()[0]) as f:
                    df = pd.read_csv(f, sep="\t", header=None,
                                     names=GKG_COLS[:27], on_bad_lines="skip",
                                     low_memory=False, encoding_errors="replace")

                uk_mask = df["SourceCommonName"].str.contains(
                    r"\.co\.uk|bbc|guardian|telegraph|daily.mail|the.sun|mirror|times",
                    case=False, na=False)
                theme_mask = df["V2Themes"].str.contains(
                    r"MIGRATION|ASYLUM|REFUGEE|ILLEGAL_IMMIGR|BORDER",
                    case=False, na=False)
                filtered = df[uk_mask | theme_mask].copy()

                if not filtered.empty:
                    def parse_tone(t):
                        try: return float(str(t).split(",")[0])
                        except: return np.nan

                    filtered["tone"]     = filtered["V2Tone"].apply(parse_tone)
                    filtered["date"]     = date_str[:8]
                    # Use DocumentIdentifier URL as the article title proxy
                    # and save V2Themes for keyword filtering downstream
                    filtered["title"]    = filtered["DocumentIdentifier"].fillna("")
                    filtered["url"]      = filtered["DocumentIdentifier"].fillna("")
                    filtered["domain"]   = filtered["SourceCommonName"].fillna("")
                    filtered["themes"]   = filtered["V2Themes"].fillna("")
                    filtered["language"] = "English"
                    all_articles.extend(
                        filtered[["date","title","url","domain","tone","themes","language"]].to_dict("records")
                    )
                    print(f"  {date_str[:8]}: {len(filtered)} UK articles")
                else:
                    print(f"  {date_str[:8]}: 0 matching")
            else:
                print(f"  {date_str[:8]}: HTTP {r.status_code}")
        except Exception as e:
            print(f"  {date_str[:8]}: {e}")
        time.sleep(1.0)

    # Method 2: DOC 2.0 API era queries (if Method 1 got <50 since we need sufficient data for the analysis) 
    if len(all_articles) < 50:
        print("\n Method 2- Falling back to DOC 2.0 era queries...")
        ERA_QUERIES = [
            ("2018-01-01","2019-03-31","UK immigration asylum migrant"),
            ("2019-04-01","2020-12-31","Brexit Party immigration UK asylum"),
            ("2021-01-01","2022-05-31","Reform UK immigration asylum migrant"),
            ("2022-06-01","2023-06-30","small boats Rwanda asylum UK immigration"),
            ("2023-07-01","2024-12-31","Reform UK Farage immigration asylum boats"),
            ("2021-01-01","2024-12-31","Reform UK Nigel Farage"),
            ("2022-01-01","2024-12-31","illegal migration UK boats channel"),
        ]
        api_url = "https://api.gdeltproject.org/api/v2/doc/doc"
        for start_str, end_str, query in ERA_QUERIES:
            for attempt in range(2):
                try:
                    params = {
                        "query":         query,
                        "mode":          "artlist",
                        "maxrecords":    250,
                        "startdatetime": start_str.replace("-","") + "000000",
                        "enddatetime":   end_str.replace("-","")   + "235959",
                        "format":        "json",
                        "sort":          "DateDesc",
                        "trans":         "googtrans",
                    }
                    r = requests.get(api_url, params=params, timeout=60)
                    if r.status_code == 200 and r.text.strip().startswith("{"):
                        arts = r.json().get("articles", [])
                        for art in arts:
                            all_articles.append({
                                "date":     art.get("seendate","")[:8],
                                "title":    art.get("title",""),
                                "url":      art.get("url",""),
                                "domain":   art.get("domain",""),
                                "tone":     art.get("tone", np.nan),
                                "language": art.get("language",""),
                            })
                        print(f"  {start_str}->{end_str} '{query[:35]}': {len(arts)} articles")
                        break
                    else:
                        time.sleep(8 * (attempt+1))
                except Exception as e:
                    print(f"  Attempt {attempt+1}: {e}")
                    time.sleep(8 * (attempt+1))
            time.sleep(4)

    # Save whatever we collected 
    if all_articles:
        df = pd.DataFrame(all_articles)
        df["date"] = pd.to_datetime(df["date"].astype(str).str[:8],
                                     format="%Y%m%d", errors="coerce")
        df = df[df.get("language","English") == "English"].dropna(subset=["date"])
        df = df[(df["date"] >= pd.Timestamp(START_DATE)) &
                (df["date"] <= pd.Timestamp(END_DATE))]
        df = df.drop_duplicates(subset=["url"])
        df.to_csv("data/raw/gdelt_raw.csv", index=False)
        print(f"\n  ✓ GDELT: saved {len(df)} articles -> data/raw/gdelt_raw.csv")
    else:
        print(""" ✗ Both methods failed. Manual fallback:
                1. Open this URL in browser (it downloads a CSV directly): https://api.gdeltproject.org/api/v2/doc/doc?query=immigration+asylum+UK&mode=artlist&maxrecords=250&format=csv&startdatetime=20180101000000&enddatetime=20241231235959
                2. Save the file as:  data/raw/gdelt_raw.csv
                3. Re-run:  python run_all.py --skip-collect
                Or use the standalone downloader:  python gdelt_direct_download.py""")

    #Google Trends
    print("\nGoogle Trends")
    try:
        from pytrends.request import TrendReq
        pt = TrendReq(hl="en-GB", tz=0)
        pt.build_payload(
            ["Reform UK", "Nigel Farage", "UK immigration", "asylum seekers UK"],
            timeframe=f"{START_DATE.strftime('%Y-%m-%d')} {END_DATE.strftime('%Y-%m-%d')}",
            geo="GB"
        )
        trends = pt.interest_over_time()
        if "isPartial" in trends.columns:
            trends = trends.drop(columns=["isPartial"])
        trends.to_csv("data/external/google_trends.csv")
        print(f"Google Trends data for {len(trends)} weeks saved")
    except Exception as e:
        print(f" Google Trends: {e}")

    #Wikipedia pageviews 
    print("\n  [Wikipedia Pageviews]")
    try:
        url = (f"https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
               f"en.wikipedia/all-access/all-agents/Reform_UK/monthly/"
               f"{START_DATE.strftime('%Y%m%d')}/{END_DATE.strftime('%Y%m%d')}")
        r = requests.get(url, headers={"User-Agent":"academic-research/1.0"}, timeout=20)
        if r.status_code == 200:
            items = r.json().get("items", [])
            wiki = pd.DataFrame(items)[["timestamp","views"]]
            wiki["date"] = pd.to_datetime(wiki["timestamp"], format="%Y%m%d00")
            wiki = wiki[["date","views"]].rename(columns={"views":"wiki_pageviews"})
            wiki.to_csv("data/external/wiki_pageviews.csv", index=False)
            print(f" Wikipedia data for {len(wiki)} months saved")
    except Exception as e:
        print(f"Wikipedia pageviews: {e}")

def clean_and_filter():
    banner("Step 2: Text Cleaning & Filtering")
    path = "data/raw/gdelt_raw.csv"
    if not os.path.exists(path):
        print(" data/raw/gdelt_raw.csv not found - run collection first")
        return pd.DataFrame()

    df = pd.read_csv(path, low_memory=False)
    print(f"  Loaded {len(df)} raw articles")

    # GDELT GKG: 'title' = article URL, 'themes' = semantic tags (V2Themes)
    # e.g. themes = "TAX_FNCACT;MIGRATION;ASYLUM_SEEKER;IMMIGRATION_POLICY"
    # We filter on themes (reliable) and build text_clean from themes + domain
    theme_col = "themes" if "themes" in df.columns else None
    
    if theme_col:
        theme_text = df[theme_col].fillna("")
        # Immigration relevance: check themes field for GDELT semantic tags
        GKG_IMMIGRATION_THEMES = [
            "MIGRATION","ASYLUM","REFUGEE","ILLEGAL_IMMIGR","BORDER",
            "IMMIGRATION","DEPORTAT","HUMAN_TRAFFICKING","ETHNIC_PERSECUTION"
        ]
        def is_relevant_gkg(row_themes):
            t = str(row_themes).upper()
            return any(th in t for th in GKG_IMMIGRATION_THEMES)
        
        df["relevant"] = theme_text.apply(is_relevant_gkg)
        df = df[df["relevant"]].copy()
        print(f"  After GKG theme filter: {len(df)} articles")
        
        # Build text_clean from themes (normalised) + domain for framing/scoring
        # Convert GKG tag format "MIGRATION;ASYLUM_SEEKER" -> "migration asylum seeker"
        def themes_to_text(t):
            if not isinstance(t, str): return ""
            words = re.sub(r"[_;]", " ", t.lower())
            words = re.sub(r"\s+", " ", words).strip()
            return words
        
        df["text_clean"] = (
            theme_text.apply(themes_to_text) + " " +
            df["domain"].fillna("").str.replace(r"[._-]", " ", regex=True)
        ).apply(clean_text)
    else:
        # Fallback for non-GKG data (DOC API articles have real titles)
        df["text_clean"] = df["title"].fillna("").apply(clean_text)
        df = df[df["text_clean"].str.len() > 10].drop_duplicates(subset=["text_clean"])
        df = df[df["text_clean"].apply(is_relevant)]
        print(f"  After keyword filter: {len(df)} articles")
    
    print(f"  Final corpus: {len(df)} articles")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    df["period"] = df["date"].apply(assign_period)

    # Normalise GDELT tone to -1 -> +1
    df["tone"] = pd.to_numeric(df["tone"], errors="coerce")
    df["sentiment_norm"] = (df["tone"] / 10.0).clip(-1, 1)

    # Framing scores
    scores = df["text_clean"].apply(framing_scores)
    df["hostile_count"]     = [s[0] for s in scores]
    df["sympathetic_count"] = [s[1] for s in scores]

    # Check both text_clean AND raw themes for reform mentions
    reform_in_text   = df["text_clean"].apply(has_reform_mention)
    if "themes" in df.columns:
        reform_in_themes = df["themes"].fillna("").str.upper().str.contains(
            r"REFORM|FARAGE|UKIP|BREXIT_PARTY", na=False)
        df["reform_comention"] = (reform_in_text | reform_in_themes).astype(int)
    else:
        df["reform_comention"] = reform_in_text.astype(int)
    print(f"  Reform co-mentions: {df['reform_comention'].sum()} / {len(df)} articles ({df['reform_comention'].mean()*100:.1f}%)")

    out_cols = ["date","text_clean","domain","sentiment_norm","tone",
                "hostile_count","sympathetic_count","reform_comention","period","url"]
    df = df[[c for c in out_cols if c in df.columns]]
    df.to_csv("data/processed/gdelt_processed.csv", index=False)
    print(f"  ✓ Saved {len(df)} processed articles -> data/processed/gdelt_processed.csv")

    period_counts = df["period"].value_counts()
    print(f"\n  Articles by period:")
    for period, count in period_counts.items():
        print(f"    {period}: {count}")
    return df

# 3- Sentiment analysis

def run_sentiment():
    banner("Step 3: Sentiment Analysis")
    path = "data/processed/gdelt_processed.csv"
    if not os.path.exists(path):
        print(" Processed file not found - run cleaning first")
        return pd.DataFrame()

    df = pd.read_csv(path, low_memory=False)
    print(f"  Loaded {len(df)} articles")

    #VADER baseline
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        sia = SentimentIntensityAnalyzer()
        df["vader_compound"] = df["text_clean"].apply(
            lambda t: sia.polarity_scores(str(t))["compound"] if isinstance(t,str) else np.nan
        )
        print(f"VADER complete")
    except ImportError:
        print(" VADER not installed (pip install vaderSentiment)")
        df["vader_compound"] = np.nan

    # RoBERTa 
    try:
        from transformers import pipeline as hf_pipeline
        from tqdm import tqdm
        print("  Loading RoBERTa model (downloads ~500MB first time)...")
        clf = hf_pipeline(
            "sentiment-analysis",
            model="cardiffnlp/twitter-roberta-base-sentiment-latest",
            truncation=True, max_length=512, device=-1
        )
        texts  = df["text_clean"].fillna("").tolist()
        scores = []
        batch_size = 32
        for i in tqdm(range(0, len(texts), batch_size), desc="  RoBERTa"):
            batch = [str(t)[:512] for t in texts[i:i+batch_size]]
            try:
                for res in clf(batch, truncation=True, max_length=512):
                    lbl, c = res["label"].lower(), res["score"]
                    scores.append(c if "positive" in lbl else (-c if "negative" in lbl else 0.0))
            except:
                scores.extend([np.nan]*len(batch))
        df["roberta_score"] = scores
        print(f" RoBERTa complete")
    except ImportError:
        print("transformers not installed - using VADER + GDELT tone only")
        df["roberta_score"] = np.nan

    # Primary sentiment column: RoBERTa if available, else VADER, else GDELT tone
    n_roberta = df["roberta_score"].notna().sum()
    n_vader   = df["vader_compound"].notna().sum()
    n_gdelt   = df["sentiment_norm"].notna().sum()
    print(f"  Scores available - RoBERTa: {n_roberta}, VADER: {n_vader}, GDELT tone: {n_gdelt}")
    
    if n_roberta >= 3:
        df["sentiment_primary"] = df["roberta_score"]
        print("  Primary sentiment: RoBERTa")
    elif n_vader >= 3:
        df["sentiment_primary"] = df["vader_compound"]
        print("  Primary sentiment: VADER")
    else:
        df["sentiment_primary"] = df["sentiment_norm"]
        print("  Primary sentiment: GDELT tone (normalised)")

    df.to_csv("data/processed/gdelt_sentiment.csv", index=False)
    print(f"   Saved -> data/processed/gdelt_sentiment.csv")
    return df

# 4- Aggregation to weekly
def aggregate_weekly():
    banner("Step 4: Aggregation (monthly - maximises data points per period)")
    path = "data/processed/gdelt_sentiment.csv"
    if not os.path.exists(path):
        print(" Sentiment file not found")
        return

    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date","sentiment_primary"])

    # Use monthly periods - with small corpora this gives far more
    # data points per political era than weekly aggregation.
    # week_start column is kept for API compatibility but holds month start.
    df["week_start"] = df["date"].dt.to_period("M").dt.start_time
    df["period"]     = df["date"].apply(assign_period)

    agg = df.groupby(["week_start","period"]).agg(
        sentiment_mean=     ("sentiment_primary",  "mean"),
        sentiment_median=   ("sentiment_primary",  "median"),
        sentiment_std=      ("sentiment_primary",  "std"),
        gdelt_tone_mean=    ("sentiment_norm",     "mean"),
        vader_mean=         ("vader_compound",     "mean"),
        article_count=      ("sentiment_primary",  "count"),
        hostile_sum=        ("hostile_count",      "sum"),
        sympathetic_sum=    ("sympathetic_count",  "sum"),
        reform_comention_n= ("reform_comention",   "sum"),
    ).reset_index()

    total = agg["hostile_sum"] + agg["sympathetic_sum"]
    agg["framing_ratio"]           = (agg["hostile_sum"] - agg["sympathetic_sum"]) / total.replace(0, np.nan)
    agg["comention_rate"]          = agg["reform_comention_n"] / agg["article_count"]
    agg["hostile_per_article"]     = agg["hostile_sum"]     / agg["article_count"]
    agg["sympathetic_per_article"] = agg["sympathetic_sum"] / agg["article_count"]

    agg.to_csv("data/processed/weekly_gdelt.csv", index=False)
    print(f"  {len(agg)} months -> data/processed/weekly_gdelt.csv")

    by_period = agg.groupby("period")["sentiment_mean"].agg(["mean","count"])
    print(f"\n  Mean sentiment by period:")
    for period, row in by_period.iterrows():
        print(f"    {period}: {row['mean']:.4f} (n={int(row['count'])} weeks)")


# 5- Analysis

def run_analysis():
    banner("Step 5: Comparative & Correlation Analysis")
    df = load_weekly()
    if df is None:
        print("  Weekly data not found")
        return
    prominence = load_prominence()

    #1.Period comparison 
    print("\n  [A] Pre/Post Period Comparison")
    from scipy.stats import mannwhitneyu
    period_order  = ["pre_brexit_party","brexit_party_era","reform_uk_era"]
    period_labels = {"pre_brexit_party":"Pre-Brexit Party (2018–Mar'19)",
                     "brexit_party_era":"Brexit Party era (Apr'19–Dec'20)",
                     "reform_uk_era":   "Reform UK era (Jan'21–Dec'24)"}

    if "period" not in df.columns:
        df["period"] = df["week_start"].apply(assign_period)

    groups = {p: df[df["period"]==p]["sentiment_mean"].dropna() for p in period_order}
    desc_rows = []
    for p, vals in groups.items():
        if len(vals) > 0:
            desc_rows.append({"period":period_labels[p],"n_weeks":len(vals),
                               "mean":round(vals.mean(),4),"median":round(vals.median(),4),
                               "std":round(vals.std(),4)})
    pd.DataFrame(desc_rows).to_csv("outputs/tables/period_stats.csv", index=False)

    pairs = [("pre_brexit_party","brexit_party_era"),
             ("pre_brexit_party","reform_uk_era"),
             ("brexit_party_era","reform_uk_era")]
    mw_rows = []
    for p1,p2 in pairs:
        if len(groups[p1])>5 and len(groups[p2])>5:
            stat, pval = mannwhitneyu(groups[p1], groups[p2], alternative="two-sided")
            sig = "***" if pval<0.001 else "**" if pval<0.01 else "*" if pval<0.05 else "ns"
            print(f"    {period_labels[p1][:25]} vs {period_labels[p2][:25]}: p={pval:.4f} {sig}")
            mw_rows.append({"comparison":f"{p1} vs {p2}","U":stat,"p":pval,"sig":sig})
    pd.DataFrame(mw_rows).to_csv("outputs/tables/mann_whitney.csv", index=False)

    # 2. Correlation with prominence 
    print("\n  [B] Correlation: sentiment vs Reform UK prominence")
    if not prominence.empty and "prominence_composite" in prominence.columns:
        from scipy import stats
        merged = df.merge(prominence[["week_start","prominence_composite"]],
                          on="week_start", how="inner").dropna(
                          subset=["sentiment_mean","prominence_composite"])
        if len(merged) >= 10:
            x, y = merged["sentiment_mean"], merged["prominence_composite"]
            pr, pp = stats.pearsonr(x, y)
            sr, sp = stats.spearmanr(x, y)
            print(f"    Pearson  r={pr:.4f}  p={pp:.4f}")
            print(f"    Spearman r={sr:.4f}  p={sp:.4f}")
            merged["rolling_corr"] = x.rolling(12, min_periods=6).corr(y)
            merged.to_csv("outputs/tables/correlation.csv", index=False)

            # 3. Lag analysis 
            print("\n  [C] Lag Correlation (+-12 weeks)")
            lag_rows = []
            for lag in range(-12, 13):
                shifted = merged["sentiment_mean"].shift(lag)
                valid   = pd.DataFrame({"y":merged["prominence_composite"].values,
                                         "x":shifted.values}).dropna()
                if len(valid) < 10: continue
                r, p = stats.pearsonr(valid["x"], valid["y"])
                lag_rows.append({"lag_weeks":lag,"pearson_r":round(r,4),"p_value":round(p,4)})
            lag_df = pd.DataFrame(lag_rows)
            if not lag_df.empty:
                best = lag_df.loc[lag_df["pearson_r"].abs().idxmax()]
                direction = ("Sentiment LEADS Reform" if best.lag_weeks>0
                             else "Reform LEADS sentiment" if best.lag_weeks<0
                             else "Contemporaneous")
                print(f"    Best lag: {int(best.lag_weeks)} wks, r={best.pearson_r:.4f} -> {direction}")
                lag_df.to_csv("outputs/tables/lag_correlation.csv", index=False)

            # 4. Granger causality 
            print("\n  [D] Granger Causality")
            try:
                from statsmodels.tsa.stattools import grangercausalitytests, adfuller
                x_vals = merged["sentiment_mean"].values
                y_vals = merged["prominence_composite"].values
                for vals, name in [(x_vals,"sentiment"),(y_vals,"prominence")]:
                    p_adf = adfuller(vals)[1]
                    if p_adf >= 0.05:
                        vals[:] = np.diff(np.append(vals[0], vals))
                        print(f"    {name}: non-stationary -> differenced")
                n = min(len(x_vals),len(y_vals))
                x_vals, y_vals = x_vals[:n], y_vals[:n]
                for label, data in [("Sentiment -> Prominence", np.column_stack([y_vals,x_vals])),
                                     ("Prominence -> Sentiment", np.column_stack([x_vals,y_vals]))]:
                    print(f"\n    H: {label}")
                    gc = grangercausalitytests(data, maxlag=4, verbose=False)
                    for lag, res in gc.items():
                        p = res[0]["ssr_ftest"][1]
                        sig = "***" if p<0.001 else "**" if p<0.01 else "*" if p<0.05 else "ns"
                        print(f"      Lag {lag}: p={p:.4f} {sig}")
            except ImportError:
                print("    statsmodels not installed - skipping Granger test")
            except Exception as e:
                print(f"    Granger error: {e}")

    # 5. Co-mention trend 
    print("\n  [E] Reform UK Co-mention Trend")
    if "comention_rate" in df.columns:
        from scipy.stats import linregress
        df["period"] = df["week_start"].apply(assign_period)
        by_period = df.groupby("period")["comention_rate"].agg(["mean","std","count"])
        print(f"    Co-mention rate by period:")
        for p, row in by_period.iterrows():
            print(f"      {p}: {row['mean']:.3f} (n={int(row['count'])})")
        clean = df.dropna(subset=["comention_rate"])
        x_days = (clean["week_start"] - clean["week_start"].min()).dt.days
        slope, _, r, p, _ = linregress(x_days, clean["comention_rate"])
        trend = "increasing" if slope>0 else "decreasing"
        sig   = f"(p={p:.4f}, {'significant' if p<0.05 else 'ns'})"
        print(f"    Trend: {trend} {sig}")
        df.to_csv("outputs/tables/comention_trend.csv", index=False)

    print("\n All analyses saved -> outputs/tables/")


# 6: VISUALISATION

def run_visualisation():
    banner("Step 6: Visualisation")
    df = load_weekly()
    if df is None:
        print("  Weekly data not found - run analysis first")
        return
    if "period" not in df.columns:
        df["period"] = df["week_start"].apply(assign_period)
    prominence = load_prominence()

    # Fig 1: Main 2-panel timeline 
    print("  [Fig 1] Main 2-panel timeline...")
    fig = plt.figure(figsize=(16, 8))
    gs  = GridSpec(2, 1, figure=fig, hspace=0.08)
    axes = [fig.add_subplot(gs[i]) for i in range(2)]
    fig.suptitle("UK Immigration Discourse: Sentiment & Reform UK Prominence (2018–2024)",
                 fontsize=13, fontweight="bold", y=0.98)

    # Panel 1: primary sentiment
    sm = df["sentiment_mean"].rolling(4, center=True).mean()
    axes[0].fill_between(df["week_start"], df["sentiment_mean"], 0,
                         where=df["sentiment_mean"]<0, alpha=0.25,
                         color=PALETTE["negative"], interpolate=True)
    axes[0].fill_between(df["week_start"], df["sentiment_mean"], 0,
                         where=df["sentiment_mean"]>=0, alpha=0.2,
                         color=PALETTE["positive"], interpolate=True)
    axes[0].plot(df["week_start"], sm, color=PALETTE["gdelt"], linewidth=2,
                 label="GDELT sentiment (4-wk MA)")
    axes[0].axhline(0, color="black", linewidth=0.5, alpha=0.4)
    axes[0].set_ylabel("Sentiment Score\n(−1 hostile -> +1 positive)")
    axes[0].set_ylim(-1, 1)
    axes[0].legend(loc="upper left", fontsize=8)
    add_period_shading(axes[0])
    add_event_lines(axes[0])

    # Panel 2: Reform UK prominence
    if not prominence.empty and "reform_trend" in prominence.columns:
        axes[1].fill_between(prominence["week_start"], prominence["reform_trend"],
                             alpha=0.55, color=PALETTE["reform"])
        axes[1].plot(prominence["week_start"], prominence["reform_trend"],
                     color=PALETTE["reform"], linewidth=1.5, label='Google: "Reform UK"')
        if "wiki_pageviews" in prominence.columns:
            ax2b = axes[1].twinx()
            ax2b.plot(prominence["week_start"], prominence["wiki_pageviews"]/1000,
                      color="gray", linewidth=1, alpha=0.5, linestyle=":", label="Wiki views (k)")
            ax2b.set_ylabel("Wikipedia views (k)", fontsize=8, color="gray")
        axes[1].set_ylabel("Google Search\nInterest (UK)")
        axes[1].legend(loc="upper left", fontsize=8)
        add_period_shading(axes[1])

    for ax in axes[:-1]: ax.set_xticklabels([])
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].xaxis.set_major_locator(mdates.YearLocator())
    axes[-1].set_xlabel("Year")

    patches = [mpatches.Patch(color=c, alpha=0.5, label=l) for l,c in [
        ("Pre-Brexit Party (2018–Mar 2019)",    PALETTE["pre"]),
        ("Brexit Party era (Apr 2019–Dec 2020)", PALETTE["transition"]),
        ("Reform UK era (Jan 2021–present)",      PALETTE["reform_era"])]]
    fig.legend(handles=patches, loc="lower center", ncol=3, fontsize=8,
               bbox_to_anchor=(0.5, 0.01))
    fig.savefig("outputs/figures/fig1_main_timeline.png")
    plt.close(fig)
    print("    Saved -> outputs/figures/fig1_main_timeline.png")

    #  Fig 2: Period comparison violin+box 
    print("  [Fig 2] Period comparison...")
    sent_path = "data/processed/gdelt_sentiment.csv"
    if os.path.exists(sent_path):
        raw = pd.read_csv(sent_path)
        raw["date"] = pd.to_datetime(raw["date"], errors="coerce")
        raw = raw.dropna(subset=["date","sentiment_primary"])
        raw["period"] = raw["date"].apply(assign_period)
        print(f"    Article-level data: {len(raw)} articles across {raw['period'].nunique()} periods")
        period_order  = ["pre_brexit_party","brexit_party_era","reform_uk_era"]
        period_labels = ["Pre-Brexit\nParty\n(2018–Mar'19)",
                         "Brexit Party\nEra\n(Apr'19–Dec'20)",
                         "Reform UK\nEra\n(Jan'21–Dec'24)"]
        colors = [PALETTE["pre"], PALETTE["transition"], PALETTE["reform_era"]]
        data_by_period = [raw[raw["period"]==p]["sentiment_primary"].dropna().values
                          for p in period_order]
        data_by_period = [(d,l,c) for d,l,c in zip(data_by_period,period_labels,colors) if len(d)>0]
        if not data_by_period:
            print("    Skipping fig2 - no sentiment data by period")
            plt.close(fig)
            return

        fig, ax = plt.subplots(figsize=(10, 6))
        fig.suptitle("Immigration Sentiment Distribution by Political Era",
                     fontsize=13, fontweight="bold")
        vals_list  = [x[0] for x in data_by_period]
        label_list = [x[1] for x in data_by_period]
        color_list = [x[2] for x in data_by_period]
        positions  = range(len(vals_list))

        # Clip y-axis to 2nd–98th percentile so box is visible inside violin
        all_vals = np.concatenate(vals_list)
        y_lo = min(float(np.percentile(all_vals, 1)), -0.75)
        #y_hi = max(float(np.percentile(all_vals, 99)), 0.4)
        y_hi = 0.02  # just a hair above zero so the axhline is visible
        # Only plot violin if enough data points
        if all(len(v) >= 5 for v in vals_list):
            vals_clipped = [np.clip(v, -1, 0) for v in vals_list]
            parts = ax.violinplot(vals_clipped, positions=list(positions),
                                  showmedians=False, showextrema=False)
            for pc, c in zip(parts["bodies"], color_list):
                pc.set_facecolor(c); pc.set_alpha(0.4)
        else:
            ax.text(0.5, 0.92, "Note: violin plots require n≥5 per period - collect more data",
                    transform=ax.transAxes, ha="center", fontsize=8, color="gray", style="italic")
        bp = ax.boxplot(vals_list, positions=list(positions), widths=0.18,
                        patch_artist=True, showfliers=False,
                        medianprops=dict(color="white", linewidth=2.5),
                        whiskerprops=dict(linewidth=1.5),
                        capprops=dict(linewidth=1.5))
        for patch, c in zip(bp["boxes"], color_list):
            patch.set_facecolor(c); patch.set_alpha(0.9)
        # Add mean marker
        for i, vals in enumerate(vals_list):
            ax.scatter(i, np.mean(vals), marker="D", s=30,
                       color="white", zorder=5, linewidths=1)
        ax.set_xticks(list(positions))
        ax.set_xticklabels(label_list, fontsize=9)
        ax.set_ylabel("Sentiment Score (−1 to +1)")
        ax.axhline(0, color="black", linewidth=0.5, alpha=0.4, linestyle="--")
        # ylim set dynamically from data percentiles
        all_combined = np.concatenate([d for d, _, _ in data_by_period])
        n_ypos = y_lo + 0.04
        for i, (d, _, _) in enumerate(data_by_period):
            ax.text(i, n_ypos, f"n={len(d):,}", ha="center", fontsize=8, color="gray")
        # Restore full y limits for n labels then reset
        ax.set_ylim(y_lo - 0.08, y_hi)
        fig.savefig("outputs/figures/fig2_period_comparison.png")
        plt.close(fig)
        print("    Saved -> outputs/figures/fig2_period_comparison.png")

    # Fig 3: Rolling correlation 
    print("  [Fig 3] Rolling correlation...")
    corr_path = "outputs/tables/correlation.csv"
    if os.path.exists(corr_path):
        corr_df = pd.read_csv(corr_path)
        corr_df["week_start"] = pd.to_datetime(corr_df["week_start"])
        fig, ax = plt.subplots(figsize=(13, 5))
        ax.set_title("Rolling 12-Week Correlation: Sentiment vs Reform UK Prominence",
                     fontsize=12, fontweight="bold")
        if "rolling_corr" in corr_df.columns:
            ax.plot(corr_df["week_start"], corr_df["rolling_corr"],
                    color=PALETTE["gdelt"], linewidth=1.8, label="12-wk rolling r")
            ax.fill_between(corr_df["week_start"], corr_df["rolling_corr"], 0,
                            where=corr_df["rolling_corr"]<0, alpha=0.2,
                            color=PALETTE["negative"], interpolate=True)
            ax.fill_between(corr_df["week_start"], corr_df["rolling_corr"], 0,
                            where=corr_df["rolling_corr"]>=0, alpha=0.2,
                            color=PALETTE["positive"], interpolate=True)
        ax.axhline(0,    color="black", linewidth=0.5)
        ax.axhline(0.3,  color="green", linewidth=0.5, alpha=0.3, linestyle=":")
        ax.axhline(-0.3, color="red",   linewidth=0.5, alpha=0.3, linestyle=":")
        ax.set_ylabel("Pearson r"); ax.set_xlabel("Week"); ax.set_ylim(-1, 1)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.xaxis.set_major_locator(mdates.YearLocator())
        add_period_shading(ax); ax.legend(fontsize=9)
        fig.savefig("outputs/figures/fig3_rolling_correlation.png")
        plt.close(fig)
        print("    Saved -> outputs/figures/fig3_rolling_correlation.png")

    # Fig 4: Lag correlation 
    print("  [Fig 4] Lag correlation...")
    lag_path = "outputs/tables/lag_correlation.csv"
    if os.path.exists(lag_path):
        lag_df = pd.read_csv(lag_path)
        if not lag_df.empty and "pearson_r" in lag_df.columns:
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.set_title("Lag Correlation: Sentiment vs Reform UK Prominence\n"
                         "(+ve lag = sentiment leads Reform; −ve = Reform leads)",
                         fontsize=11, fontweight="bold")
            bar_colors = [PALETTE["positive"] if r>0 else PALETTE["negative"]
                          for r in lag_df["pearson_r"]]
            ax.bar(lag_df["lag_weeks"], lag_df["pearson_r"],
                   color=bar_colors, alpha=0.75, width=0.7)
            for _, row in lag_df.iterrows():
                if row["p_value"] < 0.05:
                    ax.text(row["lag_weeks"],
                            row["pearson_r"] + 0.02*np.sign(row["pearson_r"]),
                            "*", ha="center", fontsize=10, fontweight="bold")
            ax.axhline(0, color="black", linewidth=0.8)
            ax.axvline(0, color="gray",  linewidth=0.8, linestyle="--", alpha=0.5)
            ax.set_xlabel("Lag (weeks)"); ax.set_ylabel("Pearson r"); ax.set_ylim(-1, 1)
            ax.text(-0.5, 0.88, "← Reform leads", fontsize=8, color="gray", ha="right")
            ax.text( 0.5, 0.88, "Sentiment leads ->", fontsize=8, color="gray", ha="left")
            fig.savefig("outputs/figures/fig4_lag_correlation.png")
            plt.close(fig)
            print("    Saved -> outputs/figures/fig4_lag_correlation.png")

    # Fig 5: Co-mention heatmap - built from article-level data 
    print("  [Fig 5] Co-mention heatmap...")
    import seaborn as sns
    sent_path = "data/processed/gdelt_sentiment.csv"
    if os.path.exists(sent_path):
        com_df = pd.read_csv(sent_path)
        com_df["date"] = pd.to_datetime(com_df["date"], errors="coerce")
        com_df = com_df.dropna(subset=["date"])
        com_df["year"]  = com_df["date"].dt.year
        com_df["month"] = com_df["date"].dt.month

        # Compute monthly co-mention rate from individual articles
        monthly = com_df.groupby(["year","month"]).agg(
            total=("reform_comention","count"),
            reform_n=("reform_comention","sum")
        ).reset_index()
        monthly["comention_rate"] = monthly["reform_n"] / monthly["total"]
        pivot = monthly.pivot(index="year", columns="month", values="comention_rate").fillna(0)

        if pivot.empty or pivot.values.max() == 0:
            print("    Skipping fig5 - no Reform co-mention signal in data")
            print("    (all articles scored 0 for reform mentions)")
        else:
            fig, ax = plt.subplots(figsize=(14, max(4, len(pivot)*0.7)))
            sns.heatmap(pivot, ax=ax, cmap="YlOrRd", fmt=".2f", annot=True,
                        linewidths=0.5, linecolor="white",
                        cbar_kws={"label":"Reform UK co-mention rate"},
                        vmin=0, vmax=min(1.0, monthly["comention_rate"].max()+0.1))
            ax.set_title("Reform UK × Immigration Co-mention Rate by Month/Year\n"
                         "(proportion of immigration articles also mentioning Reform UK / Farage)",
                         fontsize=11, fontweight="bold")
            month_map = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
                         7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}
            ax.set_xticklabels([month_map.get(int(c), str(c)) for c in pivot.columns], rotation=0)
            ax.set_ylabel("Year")
            fig.savefig("outputs/figures/fig5_comention_heatmap.png")
            plt.close(fig)
            print("    Saved -> outputs/figures/fig5_comention_heatmap.png")
    else:
        print("    Skipping fig5 - gdelt_sentiment.csv not found")

    # Fig 6: Multi-model sentiment - article-level scatter + monthly mean 
    print("  [Fig 6] Multi-measure sentiment comparison...")
    sent_path = "data/processed/gdelt_sentiment.csv"
    if os.path.exists(sent_path):
        art = pd.read_csv(sent_path)
        art["date"] = pd.to_datetime(art["date"], errors="coerce")
        art = art.dropna(subset=["date","sentiment_primary"])
        art["month"] = art["date"].dt.to_period("M").dt.start_time

        fig, ax = plt.subplots(figsize=(14, 5))
        ax.set_title("Immigration Sentiment: Three-Model Comparison (article-level + monthly mean)",
                     fontsize=12, fontweight="bold")

        # Determine actual primary model label for legend
        n_rob = art["roberta_score"].notna().sum() if "roberta_score" in art.columns else 0
        primary_label = "Primary: RoBERTa" if n_rob >= 3 else "Primary: GDELT tone"
        
        # Note: VADER scores theme-text as approx 0 (no emotional words in tags like
        # "MIGRATION;ASYLUM_SEEKER") so it is excluded from this comparison.
        # Show monthly mean +- std band for the two meaningful models.
        model_cols = [
            ("sentiment_primary", primary_label,   "#1565C0", 2.2),
            ("sentiment_norm",    "GDELT AvgTone", "#B71C1C", 1.6),
        ]
        for col, label, color, lw in model_cols:
            if col not in art.columns: continue
            valid = art.dropna(subset=[col])
            if len(valid) == 0: continue
            monthly = valid.groupby("month")[col].agg(["mean","std"]).reset_index()
            monthly.columns = ["month","mean","std"]
            monthly["std"] = monthly["std"].fillna(0)
            # Shaded std band
            ax.fill_between(monthly["month"],
                            monthly["mean"] - monthly["std"],
                            monthly["mean"] + monthly["std"],
                            alpha=0.12, color=color)
            # Mean line
            ax.plot(monthly["month"], monthly["mean"],
                    label=f"{label} (monthly mean ± std)",
                    color=color, linewidth=lw, alpha=0.9)
        
        # Add note about VADER
        ax.text(0.01, 0.04,
                "Note: VADER excluded - scores semantic theme tags as neutral (0)",
                transform=ax.transAxes, fontsize=8, color="gray", style="italic")

        ax.axhline(0, color="black", linewidth=0.5, alpha=0.4, linestyle="--")
        ax.set_ylabel("Sentiment Score (−1 to +1)")
        ax.set_xlabel("Year")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.xaxis.set_major_locator(mdates.YearLocator())
        add_period_shading(ax)
        ax.legend(fontsize=9)
        fig.savefig("outputs/figures/fig6_sentiment_models.png")
        plt.close(fig)
        print("    Saved -> outputs/figures/fig6_sentiment_models.png")
    else:
        print("    Skipping fig6 - gdelt_sentiment.csv not found")

    print("\n All figures saved -> outputs/figures/")


# Demo Mode

def generate_demo_data():
    banner("Generating synthetic demo data (GDELT-only)")
    np.random.seed(42)
    dates = pd.date_range("2018-01-01","2024-12-31", freq="D")
    n = len(dates)
    base    = np.linspace(0.1, -0.35, n)
    noise   = np.random.normal(0, 0.12, n)
    spikes  = np.zeros(n)
    for ds, mag in [("2019-04-12",-0.25),("2021-09-01",-0.3),
                    ("2022-06-15",-0.4), ("2023-11-01",-0.3),("2024-07-04",0.15)]:
        idx = int(np.argmin(abs(dates - pd.Timestamp(ds))))
        for off in range(-10, 20):
            if 0 <= idx+off < n:
                spikes[idx+off] += mag * np.exp(-abs(off)/6)
    sentiment = np.clip(base+noise+spikes, -1, 1)

    n_art   = 6000
    art_idx = sorted(np.random.choice(range(n), n_art))
    art_df  = pd.DataFrame({
        "date":           dates[art_idx],
        "text_clean":     [f"uk immigration news article {i}" for i in range(n_art)],
        "domain":         np.random.choice(["bbc.co.uk","theguardian.com",
                                             "dailymail.co.uk","telegraph.co.uk"], n_art),
        "sentiment_primary": np.clip(sentiment[art_idx] + np.random.normal(0,0.08,n_art),-1,1),
        "sentiment_norm":    np.clip(sentiment[art_idx]*0.7 + np.random.normal(0,0.06,n_art),-1,1),
        "vader_compound":    np.clip(sentiment[art_idx]*0.65 + np.random.normal(0,0.1,n_art),-1,1),
        "roberta_score":     np.clip(sentiment[art_idx] + np.random.normal(0,0.07,n_art),-1,1),
        "hostile_count":     np.random.poisson(1.8, n_art),
        "sympathetic_count": np.random.poisson(0.9, n_art),
        "reform_comention":  np.random.choice([0,1], n_art, p=[0.72,0.28]),
        "period": pd.cut(
            pd.to_datetime(dates[art_idx]).map(lambda d: d.timestamp()),
            bins=[0,
                  pd.Timestamp("2019-04-01").timestamp(),
                  pd.Timestamp("2021-01-01").timestamp(),
                  pd.Timestamp("2030-01-01").timestamp()],
            labels=["pre_brexit_party","brexit_party_era","reform_uk_era"]
        )
    })
    art_df.to_csv("data/processed/gdelt_sentiment.csv", index=False)

    weeks = pd.date_range("2018-01-01","2024-12-31", freq="W")
    reform_trend = np.clip(np.linspace(4,88,len(weeks))+np.random.normal(0,4,len(weeks)),0,100)
    trends = pd.DataFrame({"Reform UK": reform_trend}, index=weeks)
    trends.index.name = "date"
    trends.to_csv("data/external/google_trends.csv")

    months = pd.date_range("2018-01-01","2024-12-31", freq="MS")
    wiki = pd.DataFrame({"date":months,
                          "wiki_pageviews":np.clip(
                              np.linspace(800,85000,len(months))+np.random.normal(0,2500,len(months)),0,None)})
    wiki.to_csv("data/external/wiki_pageviews.csv", index=False)
    print(f"  {n_art} synthetic GDELT articles")
    print(f"  {len(weeks)} weeks of Google Trends")
    print(f"  {len(months)} months of Wikipedia pageviews")

# Main

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="UK Immigration Sentiment - GDELT pipeline")
    parser.add_argument("--demo",         action="store_true", help="Synthetic data, no internet")
    parser.add_argument("--skip-collect", action="store_true", help="Skip data collection")
    args = parser.parse_args()

    t0 = time.time()

    if args.demo:
        generate_demo_data()
        aggregate_weekly()
    elif args.skip_collect:
        print("Skipping collection - using existing data/processed/ files")
        if not os.path.exists("data/processed/gdelt_sentiment.csv"):
            print("  data/processed/gdelt_sentiment.csv not found")
            print("    Run without --skip-collect first, or use --demo")
            sys.exit(1)
    else:
        collect_gdelt()
        clean_and_filter()
        run_sentiment()
        aggregate_weekly()

    run_analysis()
    run_visualisation()

    elapsed = time.time() - t0
    banner(f"Done in {elapsed:.0f}s")
    print("  Figures : outputs/figures/")
    print("  Tables  : outputs/tables/")