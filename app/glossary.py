"""Common words in book searches that the translator gets wrong without context or accents."""

import re
import unicodedata

TERMS = {
    "adolescência": "adolescence",
    "alienígena": "alien",
    "alienígenas": "aliens",
    "astronauta": "astronaut",
    "astronautas": "astronauts",
    "bullying": "bullying",
    "crochê": "crochet",
    "depressão": "depression",
    "dinossauro": "dinosaur",
    "dinossauros": "dinosaurs",
    "divórcio": "divorce",
    "dragão": "dragon",
    "dragões": "dragons",
    "duende": "goblin",
    "duendes": "goblins",
    "espionagem": "espionage",
    "espiritismo": "spiritism",
    "faroeste": "western",
    "ficção científica": "science fiction",
    "hacker": "hacker",
    "hackers": "hackers",
    "holocausto": "holocaust",
    "lobisomem": "werewolf",
    "lobisomens": "werewolves",
    "mitologia": "mythology",
    "oceano": "ocean",
    "oceanos": "oceans",
    "robô": "robot",
    "robôs": "robots",
    "romance": "romance",
    "romances": "romance",
    "samurai": "samurai",
    "samurais": "samurai",
    "solidão": "loneliness",
    "traição": "betrayal",
    "tricô": "knitting",
    "tubarão": "shark",
    "tubarões": "sharks",
    "vikings": "vikings",
}

# right only when they are the whole request: in a sentence they often mean something else
TERMS_ALONE = {
    "avó": "grandmother",
    "avião": "airplane",
    "bolos": "cakes",
    "contos": "short stories",
    "corrida": "running",
    "costura": "sewing",
    "criação de filhos": "parenting",
    "culinária": "cooking",
    "doença": "illness",
    "escravidão": "slavery",
    "esperança": "hope",
    "evolução": "evolution",
    "física": "physics",
    "fotografia": "photography",
    "hábitos": "habits",
    "infância": "childhood",
    "luto": "grief",
    "mãe": "mother",
    "médico": "doctor",
    "paixão": "passion",
    "pai": "father",
    "perdão": "forgiveness",
    "pintura": "painting",
    "príncipe": "prince",
    "prisão": "prison",
    "quadrinhos": "comics",
    "receita": "recipe",
    "receitas": "recipes",
    "suspense": "suspense",
    "vício": "addiction",
}


def simplify(text: str) -> str:
    """Lowercase without accents, as people often type."""
    letters = unicodedata.normalize("NFD", text.lower())
    return "".join(letter for letter in letters if not unicodedata.combining(letter))


IN_SENTENCES = {simplify(term): english for term, english in TERMS.items()}
WHOLE_REQUESTS = IN_SENTENCES | {simplify(term): english for term, english in TERMS_ALONE.items()}
# longer requests have enough context, and the extra word would weigh too much
MAX_WORDS_TO_FIX = 6
BOOKS_ABOUT = re.compile(r"^(?:(?:um |uns )?livros? (?:sobre|de) )?(.*?)[\s.!?]*$")


def look_up(text: str) -> str | None:
    """The translation of requests with a single term, such as "robôs" or "livros sobre robôs"."""
    return WHOLE_REQUESTS.get(BOOKS_ABOUT.match(simplify(" ".join(text.split())))[1])


def add_missing_terms(text: str, translation: str) -> str:
    """Append the terms that the translator lost in a short request: the search needs words, not grammar."""
    if len(text.split()) > MAX_WORDS_TO_FIX:
        return translation
    words = f" {' '.join(re.findall(r'[a-z0-9]+', simplify(text)))} "
    found = translation.lower()
    # the start of the word is enough, so that "robotic" also counts for "robots"
    missing = [
        english
        for term, english in IN_SENTENCES.items()
        if f" {term} " in words and english[:5] not in found
    ]
    return " ".join([translation, *dict.fromkeys(missing)])
