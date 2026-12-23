
import ast
from io import BytesIO
from html import escape

import joblib
import pandas as pd
import streamlit as st

from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity


# ==========================================================
# 1. PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="ÉLÉGANCE | The Art of Personal Style",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ==========================================================
# 2. LUXURY EDITORIAL DESIGN
# ==========================================================

st.html("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@400;500;600;700&display=swap');

:root {
    --cream: #F8F6F1;
    --paper: #F0ECE4;
    --white: #FFFFFF;
    --black: #191919;
    --gray: #77736C;
    --gold: #A58B60;
    --line: #DDD7CC;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: var(--cream);
    color: var(--black);
}

.block-container {
    max-width: 1320px;
    padding-top: 2rem;
    padding-bottom: 4rem;
}

#MainMenu, footer, header {
    visibility: hidden;
}

/* HEADER */

.editorial-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid var(--line);
    padding-bottom: 22px;
    gap: 15px;
}

.brand-logo {
    font-family: 'Playfair Display', serif;
    font-size: 31px;
    letter-spacing: 6px;
    font-weight: 600;
    color: var(--black);
}

.brand-subtitle {
    font-size: 9px;
    letter-spacing: 4px;
    color: var(--gray);
    margin-top: 5px;
}

.header-right {
    font-size: 10px;
    letter-spacing: 2px;
    color: var(--gray);
    text-align: right;
}

/* HERO */

.hero {
    padding: 95px 20px 90px;
    text-align: center;
    border-bottom: 1px solid var(--line);
    position: relative;
}

.hero-kicker {
    font-size: 10px;
    letter-spacing: 5px;
    color: var(--gold);
    margin-bottom: 28px;
}

.hero-title {
    font-family: 'Playfair Display', serif;
    font-size: clamp(48px, 7vw, 88px);
    line-height: 1.08;
    font-weight: 400;
    color: var(--black);
    letter-spacing: -2px;
}

.hero-title em {
    font-weight: 400;
    color: var(--gold);
}

.hero-description {
    max-width: 570px;
    margin: 25px auto 0;
    color: var(--gray);
    font-size: 13px;
    line-height: 2;
}

.hero-bottom {
    margin-top: 45px;
    font-size: 9px;
    letter-spacing: 4px;
    color: #9C968B;
}

/* SECTION */

.section-kicker {
    font-size: 10px;
    letter-spacing: 4px;
    color: var(--gold);
    margin-bottom: 12px;
}

.section-heading {
    font-family: 'Playfair Display', serif;
    font-size: 38px;
    font-weight: 400;
    color: var(--black);
    margin-bottom: 8px;
}

.section-description {
    color: var(--gray);
    font-size: 13px;
    line-height: 1.8;
}

/* STREAMLIT INPUTS */

.stSelectbox label {
    font-size: 10px !important;
    letter-spacing: 2px !important;
    color: #77736C !important;
    font-weight: 600 !important;
}

div[data-baseweb="select"] > div {
    background: #FFFFFF;
    border: 1px solid var(--line);
    border-radius: 0;
    min-height: 45px;
}

/* BUTTON */

.stButton > button {
    background: var(--black);
    color: white;
    border: 1px solid var(--black);
    border-radius: 0;
    min-height: 48px;
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 3px;
    transition: all 0.3s ease;
}

.stButton > button:hover {
    background: var(--gold);
    color: white;
    border-color: var(--gold);
}

/* PRODUCT CARD */

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--white);
    border: 1px solid #E9E4DA;
    border-radius: 0;
    padding: 14px;
    transition: all 0.3s ease;
}

.product-name {
    font-family: 'Playfair Display', serif;
    font-size: 18px;
    line-height: 1.45;
    color: var(--black);
    margin-top: 13px;
    min-height: 52px;
}

.product-info {
    color: var(--gray);
    font-size: 11px;
    line-height: 2;
    letter-spacing: 0.5px;
}

.product-score {
    border-top: 1px solid var(--line);
    margin-top: 13px;
    padding-top: 12px;
    color: var(--gold);
    font-size: 10px;
    letter-spacing: 1.5px;
}

/* RESULT HEADER */

.result-heading {
    border-bottom: 1px solid var(--line);
    padding-bottom: 20px;
    margin-bottom: 25px;
}

/* FOOTER */

.editorial-footer {
    border-top: 1px solid var(--line);
    margin-top: 90px;
    padding-top: 35px;
    text-align: center;
}

.footer-brand {
    font-family: 'Playfair Display', serif;
    font-size: 23px;
    letter-spacing: 5px;
    color: var(--black);
}

.footer-subtitle {
    font-size: 9px;
    letter-spacing: 3px;
    color: var(--gray);
    margin-top: 12px;
}

.footer-credit {
    font-size: 9px;
    letter-spacing: 2px;
    color: #A49D91;
    margin-top: 25px;
}

/* RESPONSIVE */

@media (max-width: 768px) {

    .hero {
        padding: 65px 10px;
    }

    .hero-title {
        font-size: 48px;
    }

    .section-heading {
        font-size: 31px;
    }

    .brand-logo {
        font-size: 24px;
    }

}

/* ==================================
   ÉLÉGANCE — PREMIUM REFINEMENT
================================== */

/* Smooth page appearance */
.stApp {
    transition: background 0.3s ease;
}

/* Selectbox refinement */
.stSelectbox div[data-baseweb="select"] > div {
    background: #FFFFFF;
    border: 1px solid #DDD7CC;
    border-radius: 2px;
    transition: all 0.25s ease;
}

.stSelectbox div[data-baseweb="select"] > div:hover {
    border-color: #A58B60;
}

/* Input focus */
.stSelectbox div[data-baseweb="select"]:focus-within {
    border-color: #A58B60;
    box-shadow: 0 0 0 1px #A58B60;
}

/* Product card hover */
div[data-testid="stVerticalBlockBorderWrapper"] {
    transition: transform 0.3s ease,
                box-shadow 0.3s ease,
                border-color 0.3s ease;
}

div[data-testid="stVerticalBlockBorderWrapper"]:hover {
    transform: translateY(-5px);
    border-color: #C4AD87;
    box-shadow: 0 12px 30px rgba(25,25,25,0.07);
}

/* Product image */
div[data-testid="stImage"] img {
    object-fit: contain;
}

/* Recommendation button */
.stButton > button {
    letter-spacing: 3px;
    transition: all 0.3s ease;
}

/* Section spacing */
div[data-testid="stVerticalBlock"] {
    gap: 1rem;
}

/* Responsive adjustment */
@media (max-width: 768px) {
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }

    .hero-title {
        font-size: 45px;
    }
}


/* ==================================
   ÉLÉGANCE — PREMIUM PREFERENCE PANEL
================================== */

/* Filter labels */
.stSelectbox label {
    font-family: 'DM Sans', sans-serif !important;
    font-size: 10px !important;
    font-weight: 600 !important;
    letter-spacing: 2px !important;
    color: #8A7658 !important;
    margin-bottom: 10px !important;
}

/* Dropdown appearance */
.stSelectbox [data-baseweb="select"] > div {
    background: #FFFFFF !important;
    border: 1px solid #D8D0C3 !important;
    border-radius: 2px !important;
    min-height: 48px !important;
    transition: all 0.25s ease !important;
}

/* Hover effect */
.stSelectbox [data-baseweb="select"] > div:hover {
    border-color: #A58B60 !important;
}

/* Selected text */
.stSelectbox [data-baseweb="select"] {
    font-size: 12px !important;
    color: #29251F !important;
}

/* Dropdown focus */
.stSelectbox [data-baseweb="select"]:focus-within {
    box-shadow: 0 0 0 1px #A58B60 !important;
}

/* Dropdown menu */
[data-baseweb="popover"] [role="option"] {
    font-size: 12px !important;
    padding: 11px 14px !important;
}

/* Selected option */
[data-baseweb="popover"] [aria-selected="true"] {
    background: #F0ECE4 !important;
    color: #8A7658 !important;
}

/* Space between filter elements */
.stSelectbox {
    margin-bottom: 12px;
}

/* ==================================
   FIX — ÉLÉGANCE FULL WIDTH LAYOUT
================================== */

[data-testid="stMainBlockContainer"] {
    width: 100% !important;
    max-width: 1320px !important;
    padding-left: 40px !important;
    padding-right: 40px !important;
    margin-left: auto !important;
    margin-right: auto !important;
}

.block-container {
    width: 100% !important;
    max-width: 1320px !important;
}

/* Responsive */
@media (max-width: 768px) {
    [data-testid="stMainBlockContainer"] {
        padding-left: 16px !important;
        padding-right: 16px !important;
    }
}

/* ==================================
   ÉLÉGANCE — PREMIUM PRODUCT SHOWCASE
================================== */

/* Product card */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF !important;
    border: 1px solid #E7E0D5 !important;
    border-radius: 3px !important;
    padding: 18px !important;
    transition: all 0.3s ease !important;
}

/* Card hover */
div[data-testid="stVerticalBlockBorderWrapper"]:hover {
    transform: translateY(-5px);
    border-color: #B49A70 !important;
    box-shadow: 0 12px 28px rgba(30, 25, 18, 0.08);
}

/* Product image */
div[data-testid="stImage"] img {
    width: 100% !important;
    height: 250px !important;
    object-fit: contain !important;
    background: #FAF9F6;
    padding: 12px;
    box-sizing: border-box;
}

/* Product name */
.product-name {
    font-family: 'Playfair Display', serif !important;
    font-size: 17px !important;
    line-height: 1.5 !important;
    color: #25221E !important;
    margin-top: 15px !important;
    min-height: 55px;
}

/* Product information */
.product-info {
    font-family: 'DM Sans', sans-serif !important;
    font-size: 11px !important;
    line-height: 2 !important;
    color: #827B70 !important;
}

/* Similarity score */
.product-score {
    border-top: 1px solid #E8E1D6 !important;
    margin-top: 16px !important;
    padding-top: 14px !important;
    color: #A58B60 !important;
    font-size: 10px !important;
    letter-spacing: 2px !important;
    line-height: 1.8 !important;
}

/* Product grid spacing */
div[data-testid="stHorizontalBlock"] {
    gap: 20px !important;
}

/* Mobile image adjustment */
@media (max-width: 768px) {
    div[data-testid="stImage"] img {
        height: 190px !important;
    }
}

</style>
""")



# ==========================================================
# 3. LOAD DATASET AND MODEL
# ==========================================================

@st.cache_resource
def load_data():
    return pd.read_parquet(
        "dataset/fashion_clustered.parquet"
    )


@st.cache_resource
def load_model():
    return joblib.load(
        "models/tfidf_matrix.pkl"
    )


try:
    df = load_data()
    tfidf_matrix = load_model()

except Exception as e:
    st.error(f"Gagal memuat dataset atau model: {e}")
    st.stop()


# Validasi kesesuaian dataset dan model

if len(df) != tfidf_matrix.shape[0]:

    st.error(
        "Jumlah baris dataset dan TF-IDF tidak sama. "
        "Periksa kembali proses pembuatan model."
    )

    st.stop()

# ==========================================
# SESSION STATE
# ==========================================

if "recommendations" not in st.session_state:
    st.session_state.recommendations = None

if "selected_product" not in st.session_state:
    st.session_state.selected_product = None

if "favorite_products" not in st.session_state:
    st.session_state.favorite_products = []

required_columns = [
    "gender",
    "masterCategory",
    "baseColour",
    "productDisplayName",
    "articleType",
    "image"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:

    st.error(
        f"Kolom dataset tidak ditemukan: {missing_columns}"
    )

    st.stop()

# ==========================================================
# FAVORITE COLLECTION
# ==========================================================

if "favorites" not in st.session_state:
    st.session_state.favorites = []


# ==========================================================
# 4. PRODUCT IMAGE FUNCTION
# ==========================================================

def get_product_image(image_value):

    try:

        if isinstance(image_value, str):
            image_data = ast.literal_eval(image_value)

        else:
            image_data = image_value

        if not isinstance(image_data, dict):
            return None

        image_bytes = image_data.get("bytes")

        if image_bytes is None:
            return None

        image = Image.open(
            BytesIO(image_bytes)
        )

        image.load()

        return image.copy()

    except Exception:
        return None


# ==========================================================
# 5. EDITORIAL HEADER
# ==========================================================

st.html("""
<div class="editorial-header">

    <div>
        <div class="brand-logo">
            ÉLÉGANCE
        </div>

        <div class="brand-subtitle">
            THE ART OF PERSONAL STYLE
        </div>
    </div>

    <div class="header-right">
        PERSONAL STYLE JOURNAL<br>
        EST. 2026
    </div>

</div>
""")


# ==========================================================
# 6. TYPOGRAPHY HERO
# ==========================================================

st.html("""
<div class="hero">

    <div class="hero-kicker">
        PERSONAL FASHION EXPERIENCE
    </div>

    <div class="hero-title">
        Style is a way<br>
        to <em>express yourself.</em>
    </div>

    <div class="hero-description">
        Discover fashion pieces that match your personality.
        Explore curated recommendations based on your preferences
        and find a style that feels uniquely yours.
    </div>

    <div class="hero-bottom">
        DISCOVER · EXPLORE · DEFINE YOUR STYLE
    </div>

</div>
""")


# ==========================================================
# 7. PREFERENCE SECTION
# ==========================================================

st.html("""
<div style="margin-top:65px; margin-bottom:25px;">

    <div class="section-kicker">
        01 — YOUR PREFERENCES
    </div>

    <div class="section-heading">
        Find Your Style
    </div>

    <div class="section-description">
        Define your preferences and discover pieces
        that complement your personal style.
    </div>

</div>
""")


# ==========================================================
# 8. USER PREFERENCE FILTERS
# ==========================================================

col1, col2, col3 = st.columns(3)


with col1:

    preferred_gender = st.selectbox(
        "GENDER",
        ["All"] + sorted(
            df["gender"].dropna().unique().tolist()
        )
    )


with col2:

    preferred_category = st.selectbox(
        "CATEGORY",
        ["All"] + sorted(
            df["masterCategory"].dropna().unique().tolist()
        )
    )


with col3:

    preferred_color = st.selectbox(
        "COLOR",
        ["All"] + sorted(
            df["baseColour"].dropna().unique().tolist()
        )
    )



# ==========================================================
# 9. FILTER DATASET & PRODUCT SEARCH
# ==========================================================

preference_df = df.copy()

# GENDER FILTER

if preferred_gender != "All":

    preference_df = preference_df[
        preference_df["gender"] == preferred_gender
    ]

# CATEGORY FILTER

if preferred_category != "All":

    preference_df = preference_df[
        preference_df["masterCategory"] == preferred_category
    ]

# COLOR FILTER

if preferred_color != "All":

    preference_df = preference_df[
        preference_df["baseColour"] == preferred_color
    ]

st.markdown("---")

# PRODUCT SEARCH

st.markdown("""
<div class="section-kicker">
    PRODUCT DISCOVERY
</div>
""", unsafe_allow_html=True)

search_query = st.text_input(
    "SEARCH FASHION ITEMS",
    placeholder="Search product name...",
    key="product_search"
)

if search_query:

    preference_df = preference_df[
        preference_df["productDisplayName"]
        .str.contains(
            search_query,
            case=False,
            na=False
        )
    ]

# PRODUCT COUNT

st.caption(
    f"{len(preference_df)} PRODUCTS FOUND"
)

# RESET FILTER

col_reset, col_space = st.columns([1, 4])

with col_reset:

    if st.button(
        "↺ RESET FILTER",
        width="stretch"
    ):

        st.session_state.product_search = ""

        st.rerun()

# PRODUCT SELECTION

col_product, col_limit = st.columns([3, 1])

with col_product:

    available_products = (
        preference_df["productDisplayName"]
        .dropna()
        .drop_duplicates()
        .tolist()
    )

    if available_products:

        selected_product = st.selectbox(
            "SELECT YOUR FAVORITE PRODUCT",
            available_products,
            key="selected_fashion_product"
        )

    else:

        selected_product = None

        st.warning(
            "No products match your search and preferences."
        )

with col_limit:

    recommendation_limit = st.selectbox(
        "NUMBER OF RECOMMENDATIONS",
        [5, 10, 15],
        key="recommendation_limit"
    )


# ==========================================================
# 10. RECOMMENDATION BUTTON
# ==========================================================

st.markdown("")


search_button = st.button(
    "DISCOVER MY STYLE  ✦",
    width="stretch"
)



# ==========================================================
# 11. RECOMMENDATION PROCESS
# ==========================================================

if search_button and selected_product is not None:

    matching_indices = df.index[
        df["productDisplayName"] == selected_product
    ].tolist()

    if not matching_indices:

        st.error("Product not found.")

        st.session_state.recommendations = None

    else:

        product_index = matching_indices[0]

        similarity_scores = cosine_similarity(
            tfidf_matrix[product_index],
            tfidf_matrix
        ).flatten()

        sorted_indices = similarity_scores.argsort()[::-1]

        recommendations = []

        seen_products = {selected_product}

        for index in sorted_indices:

            if index == product_index:
                continue

            product = df.iloc[index]

            if preferred_gender != "All":
                if product["gender"] != preferred_gender:
                    continue

            if preferred_category != "All":
                if product["masterCategory"] != preferred_category:
                    continue

            if preferred_color != "All":
                if product["baseColour"] != preferred_color:
                    continue

            product_name = product["productDisplayName"]

            if product_name in seen_products:
                continue

            seen_products.add(product_name)

            recommendations.append(
                (index, similarity_scores[index])
            )

            if len(recommendations) >= recommendation_limit:
                break

        # SAVE RECOMMENDATION RESULTS

        st.session_state.recommendations = recommendations
        st.session_state.selected_product = selected_product
        st.session_state.preferred_gender = preferred_gender
        st.session_state.preferred_category = preferred_category


# ==========================================================
# 12. RECOMMENDATION RESULTS
# ==========================================================

if st.session_state.recommendations is not None:

    recommendations = st.session_state.recommendations
    selected_product = st.session_state.selected_product

    preferred_gender = st.session_state.preferred_gender
    preferred_category = st.session_state.preferred_category

    st.markdown("<br><br>", unsafe_allow_html=True)

    st.html("""
    <div class="result-heading">
        <div class="section-kicker">
            02 — CURATED FOR YOU
        </div>

        <div class="section-heading">
            Your Style Selection
        </div>
    </div>
    """)

    st.markdown(
        f"""
        <p style="
            color:#77736C;
            font-size:12px;
            letter-spacing:0.5px;
        ">
            SELECTED ITEM:
            <b>{escape(str(selected_product))}</b>
        </p>
        """,
        unsafe_allow_html=True
    )

    if not recommendations:

        st.warning(
            "No recommendations found. "
            "Try changing your preferences."
        )

    else:

        # RECOMMENDATION SUMMARY

        st.html(f"""
        <div style="
            display:grid;
            grid-template-columns:repeat(3, 1fr);
            gap:15px;
            margin:25px 0;
        ">

            <div style="
                background:#F0ECE4;
                padding:20px;
                border:1px solid #DDD7CC;
            ">
                <div style="
                    font-size:9px;
                    letter-spacing:2px;
                    color:#8A7658;
                ">
                    SELECTED PRODUCT
                </div>

                <div style="
                    font-family:'Playfair Display',serif;
                    font-size:16px;
                    margin-top:10px;
                    color:#191919;
                ">
                    {escape(str(selected_product))}
                </div>
            </div>

            <div style="
                background:#F0ECE4;
                padding:20px;
                border:1px solid #DDD7CC;
            ">
                <div style="
                    font-size:9px;
                    letter-spacing:2px;
                    color:#8A7658;
                ">
                    RECOMMENDATIONS
                </div>

                <div style="
                    font-family:'Playfair Display',serif;
                    font-size:27px;
                    margin-top:8px;
                    color:#191919;
                ">
                    {len(recommendations)}
                </div>
            </div>

            <div style="
                background:#F0ECE4;
                padding:20px;
                border:1px solid #DDD7CC;
            ">
                <div style="
                    font-size:9px;
                    letter-spacing:2px;
                    color:#8A7658;
                ">
                    STYLE PREFERENCE
                </div>

                <div style="
                    font-family:'Playfair Display',serif;
                    font-size:16px;
                    margin-top:10px;
                    color:#191919;
                ">
                    {escape(str(preferred_gender))} ·
                    {escape(str(preferred_category))}
                </div>
            </div>

        </div>
        """)

        cols = st.columns(3)

        for i, (index, score) in enumerate(recommendations):

            product = df.iloc[index]
            product_id = product["id"]

            with cols[i % 3]:

                with st.container(border=True):

                    product_image = get_product_image(
                        product["image"]
                    )

                    if product_image is not None:

                        st.image(
                            product_image,
                            width="stretch"
                        )

                    else:

                        st.markdown("✦ Image unavailable")

                    product_name = escape(
                        str(product["productDisplayName"])
                    )

                    article_type = escape(
                        str(product["articleType"])
                    )

                    base_colour = escape(
                        str(product["baseColour"])
                    )

                    gender = escape(
                        str(product["gender"])
                    )

                    st.markdown(
                        f"""
                        <div class="product-name">
                            {product_name}
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    st.markdown(
                        f"""
                        <div class="product-info">
                            {article_type}<br>
                            {base_colour} · {gender}
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    st.markdown(
                        f"""
                        <div class="product-score">
                            SIMILARITY SCORE
                            <br><br>
                            {score:.4f}
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                # PRODUCT DETAIL BUTTON

                with st.expander("VIEW DETAILS"):

                    st.markdown("### Product Information")

                    st.write("**Product Name:**")
                    st.write(product["productDisplayName"])

                    st.write("**Article Type:**")
                    st.write(product["articleType"])

                    st.write("**Category:**")
                    st.write(product["masterCategory"])

                    st.write("**Sub Category:**")
                    st.write(product["subCategory"])

                    st.write("**Color:**")
                    st.write(product["baseColour"])

                    st.write("**Gender:**")
                    st.write(product["gender"])

                    st.write("**Season:**")
                    st.write(product["season"])

                    st.write("**Usage:**")
                    st.write(product["usage"])

                    st.write("**Similarity Score:**")
                    st.write(f"{score:.4f}")

                    # FAVORITE BUTTON

                    is_favorite = product_id in st.session_state.favorite_products

                    if is_favorite:

                        if st.button(
                            "♥ SAVED TO FAVORITES",
                            key=f"favorite_{product_id}",
                            width="stretch"
                        ):

                            st.session_state.favorite_products.remove(
                                product_id
                            )

                            st.rerun()

                    else:

                        if st.button(
                            "♡ SAVE TO FAVORITES",
                            key=f"favorite_{product_id}",
                            width="stretch"
                        ):

                            st.session_state.favorite_products.append(
                                product_id
                            )

                            st.rerun()


# ==========================================================
# 12B. FAVORITE COLLECTION
# ==========================================================

st.markdown("<br><br>", unsafe_allow_html=True)

st.html("""
<div class="result-heading">
    <div class="section-kicker">
        03 — YOUR PERSONAL COLLECTION
    </div>

    <div class="section-heading">
        Favorite Collection
    </div>
</div>
""")

favorite_ids = st.session_state.favorite_products

if not favorite_ids:

    st.markdown(
        """
        <p style="
            color:#827B70;
            font-size:12px;
            letter-spacing:0.5px;
        ">
            Your collection is empty.
            Save your favorite fashion pieces to see them here.
        </p>
        """,
        unsafe_allow_html=True
    )

else:

    favorite_df = df[
        df["id"].isin(favorite_ids)
    ]

    st.caption(
        f"{len(favorite_df)} PRODUCTS IN YOUR COLLECTION"
    )

    favorite_cols = st.columns(3)

    for i, (_, product) in enumerate(favorite_df.iterrows()):

        with favorite_cols[i % 3]:

            with st.container(border=True):

                favorite_image = get_product_image(
                    product["image"]
                )

                if favorite_image is not None:

                    st.image(
                        favorite_image,
                        width="stretch"
                    )

                st.markdown(
                    f"""
                    <div class="product-name">
                        {escape(str(product["productDisplayName"]))}
                    </div>

                    <div class="product-info">
                        {escape(str(product["articleType"]))}<br>
                        {escape(str(product["baseColour"]))} ·
                        {escape(str(product["gender"]))}
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                if st.button(
                    "REMOVE FROM COLLECTION",
                    key=f"remove_favorite_{product['id']}",
                    width="stretch"
                ):

                    st.session_state.favorite_products.remove(
                        product["id"]
                    )

                    st.rerun()


# ==========================================================
# 13. FASHION ANALYTICS DASHBOARD
# ==========================================================

st.markdown("<br><br>", unsafe_allow_html=True)

st.html("""
<div class="result-heading">

    <div class="section-kicker">
        04 — FASHION INSIGHTS
    </div>

    <div class="section-heading">
        Fashion Analytics
    </div>

</div>
""")

st.markdown(
    """
    <p style="
        color:#77736C;
        font-size:12px;
    ">
        Explore fashion trends and dataset distribution.
    </p>
    """,
    unsafe_allow_html=True
)

# DATA SUMMARY

total_products = len(df)

total_categories = df["masterCategory"].nunique()

total_genders = df["gender"].nunique()

total_clusters = df["cluster"].nunique()

metric1, metric2, metric3, metric4 = st.columns(4)

with metric1:
    st.metric(
        "TOTAL PRODUCTS",
        f"{total_products:,}"
    )

with metric2:
    st.metric(
        "CATEGORIES",
        total_categories
    )

with metric3:
    st.metric(
        "GENDER TYPES",
        total_genders
    )

with metric4:
    st.metric(
        "K-MEANS CLUSTERS",
        total_clusters
    )


st.markdown("---")

# CHART DATA

category_data = (
    df["masterCategory"]
    .value_counts()
    .head(8)
)

gender_data = (
    df["gender"]
    .value_counts()
)

color_data = (
    df["baseColour"]
    .value_counts()
    .head(10)
)

cluster_data = (
    df["cluster"]
    .value_counts()
    .sort_index()
)

# CHART LAYOUT

chart_col1, chart_col2 = st.columns(2)

with chart_col1:

    st.markdown("### Product Categories")

    st.bar_chart(
        category_data,
        horizontal=True
    )

    st.markdown("### Gender Distribution")

    st.bar_chart(
        gender_data
    )

with chart_col2:

    st.markdown("### Popular Product Colors")

    st.bar_chart(
        color_data,
        horizontal=True
    )

    st.markdown("### K-Means Cluster Distribution")

    st.bar_chart(
        cluster_data
    )

st.caption(
    "Fashion Analytics powered by Pandas and K-Means Clustering."
)

