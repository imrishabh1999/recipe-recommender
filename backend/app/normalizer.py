"""Ingredient normalization.

Dataset ingredients and user-typed ingredients never match as raw strings.
The dataset says "fresh roma tomatoes", the user types "2 large tomato".
This module maps both onto the same canonical token.

Cascade: clean -> singularize -> alias -> exact vocab -> fuzzy match.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rapidfuzz import fuzz as rf_fuzz
from rapidfuzz import process as rf_process

# Words that describe preparation or quality, not the ingredient itself.
# Stripping these collapses "fresh chopped basil" and "basil" into one token.
DESCRIPTORS = {
    "fresh", "freshly", "frozen", "canned", "dried", "dry", "raw", "cooked",
    "uncooked", "ripe", "large", "small", "medium", "extra", "jumbo", "whole",
    "chopped", "minced", "sliced", "diced", "grated", "shredded", "crushed",
    "packed", "peeled", "seeded", "trimmed", "boneless", "skinless", "lean",
    "unsalted", "salted", "sweetened", "unsweetened", "low", "reduced", "fat",
    "nonfat", "free", "light", "quality", "good", "prepared", "warm", "cold",
    "hot", "room", "temperature", "optional", "divided", "plus", "more",
    "taste", "needed", "garnish", "serving", "thin", "thick", "fine", "coarse",
    "organic", "natural", "pure", "real", "homemade", "store", "bought",
}

# Words whose removal would change the ingredient's identity.
PROTECTED = {"ground", "green", "red", "white", "black", "brown", "sweet",
             "sour", "bell", "heavy", "double", "baking", "olive", "sesame"}

# Plural forms that break the naive singularization rules below.
IRREGULAR_PLURALS = {
    "molasses": "molasses", "asparagus": "asparagus", "couscous": "couscous",
    "hummus": "hummus", "swiss": "swiss", "bass": "bass", "grits": "grits",
    "oats": "oats", "greens": "greens", "sprouts": "sprouts", "beans": "bean",
    "leaves": "leaf", "loaves": "loaf", "halves": "half", "knives": "knife",
    "chives": "chives", "olives": "olive", "anchovies": "anchovy",
    "chilies": "chile", "chillies": "chile", "chiles": "chile",
    "chilis": "chile", "chili": "chile", "chilli": "chile", "chillis": "chile",
    "berries": "berry", "cherries": "cherry", "peas": "pea",
    "potatoes": "potato", "tomatoes": "tomato", "noodles": "noodle",
}

# Measure words that attach to an ingredient without changing what it is.
# "garlic cloves" and "garlic" must collapse to the same token, otherwise a
# user typing "garlic" never retrieves recipes calling for cloves.
UNIT_NOUNS = {
    "clove", "leaf", "leave", "sprig", "bunch", "head", "stalk", "stick",
    "floret", "kernel", "wedge", "slice", "piece", "cube", "strip", "spear",
    "fillet", "filet", "half", "quarter", "chunk", "segment", "pod", "bulb",
}

# User-side synonyms. Indian/British English and common informal names that
# never appear in a US recipe corpus.
ALIASES = {
    "capsicum": "bell pepper", "shimla mirch": "bell pepper",
    "curd": "yogurt", "dahi": "yogurt", "coriander": "cilantro",
    "dhania": "cilantro", "hara dhania": "cilantro",
    "brinjal": "eggplant", "aubergine": "eggplant", "baingan": "eggplant",
    "ladyfinger": "okra", "lady finger": "okra", "bhindi": "okra",
    "courgette": "zucchini", "rocket": "arugula",
    "spring onion": "green onion", "scallion": "green onion",
    "hari mirch": "green chile", "chilli": "chile", "chilli pepper": "chile",
    "aloo": "potato", "pyaz": "onion", "lehsun": "garlic", "adrak": "ginger",
    "tamatar": "tomato", "atta": "flour", "maida": "flour",
    "besan": "chickpea flour", "chana dal": "chickpea", "rajma": "kidney bean",
    "dal": "lentil", "daal": "lentil", "dhal": "lentil", "moong": "lentil",
    "moong dal": "lentil", "toor dal": "lentil", "arhar dal": "lentil",
    "masoor dal": "red lentil", "urad dal": "black lentil",
    "sooji": "semolina", "rava": "semolina", "suji": "semolina",
    "poha": "rice flake", "sabudana": "tapioca pearl", "gobi": "cauliflower",
    "matar": "green pea", "palak": "spinach", "methi": "fenugreek leaf",
    "nimbu": "lemon", "kadhi patta": "curry leaf", "elaichi": "cardamom",
    "dalchini": "cinnamon", "saunf": "fennel seed", "ajwain": "carom seed",
    "hing": "asafoetida", "kali mirch": "black pepper", "sarson": "mustard",
    "jeera": "cumin seed", "haldi": "turmeric", "namak": "salt",
    "cheeni": "sugar", "doodh": "milk", "makhan": "butter", "dahee": "yogurt",
    "corn flour": "cornstarch", "cornflour": "cornstarch",
    "caster sugar": "sugar", "icing sugar": "powdered sugar",
    "double cream": "heavy cream", "single cream": "cream",
    "minced beef": "ground beef", "mince": "ground beef",
    "prawns": "shrimp", "prawn": "shrimp",
    "soya sauce": "soy sauce", "capsicums": "bell pepper",
    "curry leaves": "curry leaf", "mutton": "lamb",
}

# Assumed present in every kitchen. Without this, every recipe reports
# "missing: salt" and the scoring becomes meaningless.
#
# Spices belong here too. A curry listing turmeric, cumin and garam masala
# is not eight ingredients short of makeable -- those live in the cupboard.
# Treating them as missing filtered out every real dish in testing.
PANTRY_STAPLES = {
    # basics
    "salt", "water", "black pepper", "pepper", "sugar", "vegetable oil",
    "olive oil", "cooking oil", "oil", "cooking spray", "ice", "ice cube",
    "ghee", "salt and pepper", "salt pepper", "salt ground black pepper",
    # ground spices
    "turmeric", "cumin", "cumin seed", "cumin powder", "coriander powder",
    "coriander seed", "garam masala", "red chile powder", "chile powder",
    "chili powder", "paprika", "cinnamon", "cardamom", "clove", "nutmeg",
    "bay", "bay leaf", "mustard seed", "fenugreek seed", "carom seed",
    "asafoetida", "amchur", "chaat masala", "black salt", "curry powder",
    "italian spice", "oregano", "dried oregano", "dried basil", "dried thyme",
    "saffron", "vanilla extract", "baking soda", "baking powder",
}

_PAREN = re.compile(r"\([^)]*\)")
_NONALPHA = re.compile(r"[^a-z\s-]")
_MULTISPACE = re.compile(r"\s+")


def _singularize(word: str) -> str:
    if word in IRREGULAR_PLURALS:
        return IRREGULAR_PLURALS[word]
    if len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "sses", "xes", "zes")):
        return word[:-2]
    if word.endswith("oes"):
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def clean_text(raw: str) -> str:
    """Strip quantities, units, and preparation descriptors."""
    s = raw.lower().strip()
    s = _PAREN.sub(" ", s)
    s = _NONALPHA.sub(" ", s)
    s = _MULTISPACE.sub(" ", s).strip()

    tokens = [t for t in s.split() if t]
    kept = []
    for t in tokens:
        if t in PROTECTED:
            kept.append(t)
        elif t in DESCRIPTORS:
            continue
        else:
            kept.append(_singularize(t))

    # Drop a trailing measure word ("garlic clove" -> "garlic"). Skipped where
    # the leaf itself is the ingredient -- "bay" alone is not an ingredient.
    leaf_is_the_ingredient = {"bay", "curry", "kaffir", "lime", "grape",
                              "banana", "fig", "mint", "shiso"}
    while len(kept) > 1 and kept[-1] in UNIT_NOUNS:
        if kept[-1] in ("leaf", "leave") and kept[-2] in leaf_is_the_ingredient:
            break
        kept = kept[:-1]

    # If descriptors ate the whole string, fall back to the singularized original.
    if not kept:
        kept = [_singularize(t) for t in tokens]
    return " ".join(kept).strip()


def canonicalize(raw: str) -> str:
    """Full normalization of a single ingredient string."""
    s = raw.lower().strip()
    if s in ALIASES:
        s = ALIASES[s]
    cleaned = clean_text(s)
    if cleaned in ALIASES:
        cleaned = ALIASES[cleaned]
        cleaned = clean_text(cleaned)
    return cleaned


@dataclass
class MatchResult:
    """Outcome of matching one user-typed ingredient against the vocabulary."""
    raw: str
    canonical: str | None
    ingredient_id: int | None
    method: str  # exact | alias | fuzzy | unmatched
    score: float


class IngredientVocab:
    """Canonical ingredient vocabulary built from the recipe corpus."""

    def __init__(self, canonical_names: list[str]):
        self.names = canonical_names
        self.name_to_id = {n: i for i, n in enumerate(canonical_names)}
        self.id_to_name = {i: n for i, n in enumerate(canonical_names)}

    def __len__(self) -> int:
        return len(self.names)

    def match(self, raw: str, fuzzy_cutoff: int = 86) -> MatchResult:
        cleaned_alias = raw.lower().strip() in ALIASES
        canonical = canonicalize(raw)

        if not canonical:
            return MatchResult(raw, None, None, "unmatched", 0.0)

        if canonical in self.name_to_id:
            method = "alias" if cleaned_alias else "exact"
            return MatchResult(raw, canonical, self.name_to_id[canonical], method, 100.0)

        # Plain Levenshtein ratio, not the default partial matcher. WRatio
        # scored "dal" against "vidalia onion" above 86 because the substring
        # is present, which silently produced a wrong -- not empty -- answer.
        hit = rf_process.extractOne(
            canonical,
            self.names,
            scorer=rf_fuzz.ratio,
            score_cutoff=fuzzy_cutoff,
        )
        if hit:
            name, score, _ = hit
            # Guard against a short query matching a much longer name.
            if abs(len(name) - len(canonical)) <= max(4, len(canonical) // 2):
                return MatchResult(raw, name, self.name_to_id[name], "fuzzy", float(score))

        return MatchResult(raw, None, None, "unmatched", 0.0)

    def match_many(self, raws: list[str]) -> list[MatchResult]:
        return [self.match(r) for r in raws]
