"""Handcrafted features (V2/V3): explicit *hints* about geography, data origin and study type.

They are binary indicators fed to the Logistic Regression next to TF-IDF: the model learns
their weight, so none of them acts as an exclusion rule.

The functions are stateless (pure regex on each article): nothing is fitted, so computing
them inside cross-validation cannot leak information between folds.

Country lists: World Bank income classification, FY2026 snapshot (July 2025), written from
memory -> CHECK against the official list (and against the LMIC definition used by the
annotators) before relying on it. Recently reclassified countries (e.g. Russia, Bulgaria,
Costa Rica, Panama) are borderline: the income group at data-collection time may differ.
"""
import re
import unicodedata

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- country lists
# LMIC = low + lower-middle + upper-middle income. Names + frequent adjectives, lower case, no accents.
LMIC_TERMS = [
    # low income
    "afghanistan", "afghan", "burkina faso", "burundi", "central african republic", "chad",
    "congo", "drc", "eritrea", "ethiopia", "ethiopian", "gambia", "guinea-bissau", "north korea", "dprk",
    "liberia", "madagascar", "malawi", "malawian", "mali", "mozambique", "niger", "rwanda", "rwandan",
    "sierra leone", "somalia", "somali", "south sudan", "sudan", "sudanese", "syria", "syrian", "togo",
    "uganda", "ugandan", "yemen",
    # lower-middle income
    "angola", "bangladesh", "bangladeshi", "benin", "bhutan", "bolivia", "cabo verde", "cape verde",
    "cambodia", "cameroon", "comoros", "cote d'ivoire", "ivory coast", "djibouti", "egypt", "egyptian",
    "eswatini", "swaziland", "ghana", "ghanaian", "guinea", "haiti", "honduras", "india", "indian",
    "iran", "iranian", "jordan", "kenya", "kenyan", "kiribati", "kyrgyz", "kyrgyzstan", "lao", "laos",
    "lebanon", "lebanese", "lesotho", "mauritania", "micronesia", "mongolia", "morocco", "moroccan",
    "myanmar", "nepal", "nepalese", "nepali", "nicaragua", "nigeria", "nigerian", "pakistan", "pakistani",
    "papua new guinea", "philippines", "filipino", "samoa", "sao tome", "senegal", "solomon islands",
    "sri lanka", "tajikistan", "tanzania", "tanzanian", "timor-leste", "tunisia", "uzbekistan", "vanuatu",
    "vietnam", "viet nam", "vietnamese", "palestine", "palestinian", "gaza", "west bank", "zambia",
    "zambian", "zimbabwe", "zimbabwean",
    # upper-middle income
    "albania", "algeria", "argentina", "argentinian", "armenia", "azerbaijan", "belarus", "belize",
    "bosnia", "botswana", "brazil", "brazilian", "china", "chinese", "colombia", "colombian", "cuba",
    "dominican republic", "ecuador", "el salvador", "equatorial guinea", "fiji", "gabon", "grenada",
    "guatemala", "indonesia", "indonesian", "iraq", "iraqi", "jamaica", "kazakhstan", "kosovo", "libya",
    "malaysia", "malaysian", "maldives", "marshall islands", "mauritius", "mexico", "mexican", "moldova",
    "montenegro", "namibia", "north macedonia", "paraguay", "peru", "peruvian", "serbia", "south africa",
    "south african", "suriname", "thailand", "thai", "tonga", "turkey", "turkiye", "turkish",
    "turkmenistan", "tuvalu", "ukraine", "ukrainian", "venezuela",
]

HIC_TERMS = [
    "united states", "usa", "u.s.", "canada", "canadian", "united kingdom", "uk", "england", "scotland",
    "wales", "british", "ireland", "irish", "france", "french", "germany", "german", "italy", "italian",
    "spain", "spanish", "portugal", "portuguese", "netherlands", "dutch", "belgium", "belgian",
    "luxembourg", "switzerland", "swiss", "austria", "austrian", "denmark", "danish", "norway",
    "norwegian", "sweden", "swedish", "finland", "finnish", "iceland", "poland", "polish", "czech",
    "slovakia", "slovenia", "hungary", "hungarian", "croatia", "romania", "bulgaria", "greece", "greek",
    "cyprus", "malta", "estonia", "latvia", "lithuania", "japan", "japanese", "south korea",
    "republic of korea", "korean", "taiwan", "taiwanese", "hong kong", "singapore", "australia",
    "australian", "new zealand", "israel", "israeli", "saudi arabia", "saudi", "united arab emirates",
    "uae", "qatar", "kuwait", "bahrain", "oman", "chile", "chilean", "uruguay", "panama", "russia",
    "russian", "costa rica", "trinidad", "bahamas", "barbados", "brunei", "macao", "macau",
    "puerto rico", "seychelles", "guyana",
]

LMIC_GENERIC = [
    r"low[- ]and[- ]middle[- ]income", r"low[- ]income countr", r"middle[- ]income countr", r"lmics?",
    r"developing countr", r"resource[- ](?:limited|poor|constrained) setting", r"sub[- ]saharan",
    r"global south", r"low[- ]resource setting",
]
HIC_GENERIC = [r"high[- ]income countr", r"europe", r"european", r"north america", r"scandinavia"]

# --------------------------------------------------------------------------- data origin
ORIGINAL_COLLECTION = [
    r"(?:were|was) (?:recruited|enrolled|interviewed|surveyed)", r"we (?:recruited|enrolled|collected|"
    r"interviewed|surveyed|conducted|administered)", r"data (?:were|was) collected", r"were collected from",
    r"samples (?:were|was) (?:collected|obtained|taken)", r"(?:semi-)?structured questionnaire",
    r"(?:in-depth|key informant|face-to-face|semi-structured) interview", r"focus group",
    r"household survey", r"community[- ]based (?:cross[- ]sectional|survey|study)",
    r"(?:cross[- ]sectional|case[- ]control|cohort) study was conducted", r"prospective(?:ly)?",
    r"field ?work", r"we followed",
]
EXISTING_NAMED = [
    r"tcga", r"cancer genome atlas", r"\bgeo\b", r"gene expression omnibus", r"mimic[- ]?(?:iii|iv|ii)(?![a-z])", r"mimic database",
    r"uk biobank", r"nhanes", r"demographic and health survey", r"\bdhs\b", r"global burden of disease",
    r"\bgbd\b", r"\bseer\b", r"\bnhis\b", r"\bmics\b", r"multiple indicator cluster", r"icgc", r"gtex",
    r"\bcharls\b", r"\bclhls\b", r"\bnfhs\b", r"national family health survey", r"\bfinngen\b",
    r"\bgwas catalog\b", r"\bkaggle\b", r"\bisic\b", r"physionet", r"\bwho (?:database|data)",
    r"world bank data", r"\bihme\b", r"\bpdb\b", r"\bgenbank\b",
]
EXISTING_GENERIC = [
    r"publicly available", r"public(?:ly)? (?:database|dataset|data ?set)", r"open[- ]access (?:database|dataset)",
    r"(?:downloaded|retrieved|extracted|obtained) from (?:the )?(?:[a-z-]+ ){0,4}(?:database|dataset|repository|registry)",
    r"secondary (?:data )?analysis", r"mendelian randomi[sz]ation", r"bioinformatic", r"benchmark dataset",
    r"existing (?:data|dataset|database)", r"previously (?:published|collected) data",
]

# --------------------------------------------------------------------------- study types
STUDY_TYPES = {
    "study_review": [r"systematic review", r"meta-analys", r"scoping review", r"narrative review",
                     r"literature review", r"umbrella review", r"this review"],
    "study_animal_invitro": [r"\bmice\b", r"\bmouse\b", r"\brats?\b", r"in vitro", r"cell lines?",
                             r"zebrafish", r"murine", r"in vivo"],
    "study_modelling_ml": [r"machine learning", r"deep learning", r"neural network", r"simulation",
                           r"mathematical model", r"computational model", r"algorithm"],
    "study_trial": [r"randomi[sz]ed", r"clinical trial", r"\brct\b"],
    "study_qualitative": [r"qualitative", r"thematic analysis", r"focus group"],
    "study_case_report": [r"case report", r"we (?:report|present|describe) (?:a|an|the) case"],
}
# PubMed publication types (metadata available at deployment time via fetch_pubmed).
PUBTYPE_FLAGS = {
    "pt_review": r"review|meta-analysis",
    "pt_trial": r"clinical trial|randomized controlled trial",
    "pt_case_report": r"case reports",
}


# --------------------------------------------------------------------------- compilation
def _normalize(text):
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    return text.lower()


def _terms_regex(terms):
    """Exact word/phrase match for a list of literal terms."""
    escaped = sorted((re.escape(t) for t in terms), key=len, reverse=True)
    return re.compile(r"(?<![a-z])(?:" + "|".join(escaped) + r")(?![a-z])")


def _patterns_regex(patterns):
    return re.compile(r"(?<![a-z])(?:" + "|".join(patterns) + r")")


_LMIC = _terms_regex(LMIC_TERMS)
_HIC = _terms_regex(HIC_TERMS)
_LMIC_GEN = _patterns_regex(LMIC_GENERIC)
_HIC_GEN = _patterns_regex(HIC_GENERIC)
_ORIG = _patterns_regex(ORIGINAL_COLLECTION)
_EXIST_NAMED = _patterns_regex(EXISTING_NAMED)
_EXIST_GEN = _patterns_regex(EXISTING_GENERIC)
_STUDY = {k: _patterns_regex(v) for k, v in STUDY_TYPES.items()}
_PUBTYPE = {k: re.compile(v) for k, v in PUBTYPE_FLAGS.items()}

FEATURE_NAMES = (
    ["lmic_country", "lmic_in_title", "lmic_generic", "hic_country", "hic_only", "multi_country",
     "orig_collection", "orig_collection_strong", "existing_named_db", "existing_generic",
     "existing_without_orig"]
    + list(STUDY_TYPES) + list(PUBTYPE_FLAGS)
)


def article_features(title, abstract, pub_types=""):
    """Binary hint features for one article (dict feature -> 0/1)."""
    t, a = _normalize(title), _normalize(abstract)
    text = f"{t} {a}"
    pt = _normalize(pub_types if isinstance(pub_types, str) else "")

    lmic_hits = set(_LMIC.findall(text))
    hic_hits = set(_HIC.findall(text)) - {"korean"} if "north korea" in text else set(_HIC.findall(text))
    lmic = bool(lmic_hits) or bool(_LMIC_GEN.search(text))
    hic = bool(hic_hits) or bool(_HIC_GEN.search(text))
    n_orig = len(_ORIG.findall(text))
    existing = bool(_EXIST_NAMED.search(text)) or bool(_EXIST_GEN.search(text))

    f = {
        "lmic_country": bool(lmic_hits),
        "lmic_in_title": bool(_LMIC.search(t)),
        "lmic_generic": bool(_LMIC_GEN.search(text)),
        "hic_country": bool(hic_hits),
        "hic_only": hic and not lmic,
        "multi_country": len(lmic_hits | hic_hits) >= 3,
        "orig_collection": n_orig >= 1,
        "orig_collection_strong": n_orig >= 2,
        "existing_named_db": bool(_EXIST_NAMED.search(text)),
        "existing_generic": bool(_EXIST_GEN.search(text)),
        "existing_without_orig": existing and n_orig == 0,
    }
    f.update({k: bool(rx.search(text)) for k, rx in _STUDY.items()})
    f.update({k: bool(rx.search(pt)) for k, rx in _PUBTYPE.items()})
    return {k: int(f[k]) for k in FEATURE_NAMES}


def handcrafted_features(df):
    """DataFrame (title, abstract, pub_types) -> float matrix (n_articles x n_features).

    Used inside the sklearn pipeline through a FunctionTransformer.
    """
    pub = df["pub_types"] if "pub_types" in df else pd.Series([""] * len(df), index=df.index)
    rows = [article_features(t, a, p) for t, a, p in zip(df["title"], df["abstract"], pub)]
    return np.array([[r[k] for k in FEATURE_NAMES] for r in rows], dtype=float)


def handcrafted_feature_names(transformer=None, input_features=None):
    return np.array(FEATURE_NAMES, dtype=object)


def features_frame(df):
    """Same features as a readable DataFrame (for diagnostics and error analysis)."""
    return pd.DataFrame(handcrafted_features(df).astype(int), columns=FEATURE_NAMES, index=df.index)
