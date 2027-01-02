"""Common words in book searches that the translator gets wrong without context or accents."""

import re
import unicodedata

TERMS = {
    "adolescência": "adolescence",
    "alienígena": "alien",
    "alienígenas": "aliens",
    "aranha": "spider",
    "aranhas": "spiders",
    "astronauta": "astronaut",
    "astronautas": "astronauts",
    "bullying": "bullying",
    "casa mal assombrada": "haunted house",
    "casarão": "mansion",
    "cirurgiã": "surgeon",
    "cirurgião": "surgeon",
    "crochê": "crochet",
    "dançarina": "dancer",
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
    "everest": "everest",
    "exército": "army",
    "faraó": "pharaoh",
    "faraós": "pharaohs",
    "faroeste": "western",
    "feitiço": "spell",
    "feitiços": "spells",
    "ficção científica": "science fiction",
    "gladiador": "gladiator",
    "gladiadores": "gladiators",
    "hacker": "hacker",
    "hackers": "hackers",
    "holocausto": "holocaust",
    "idade média": "middle ages",
    "ioga": "yoga",
    "islã": "islam",
    "lobisomem": "werewolf",
    "lobisomens": "werewolves",
    "marte": "mars",
    "mitologia": "mythology",
    "múmia": "mummy",
    "múmias": "mummies",
    "oceano": "ocean",
    "oceanos": "oceans",
    "padaria": "bakery",
    "personagem": "character",
    "pinguim": "penguin",
    "pinguins": "penguins",
    "realeza": "royalty",
    "robô": "robot",
    "robôs": "robots",
    "romance": "romance",
    "romance gay": "gay romance",
    "romances": "romance",
    "samurai": "samurai",
    "samurais": "samurai",
    "serial killer": "serial killer",
    "solidão": "loneliness",
    "tempestade": "storm",
    "templários": "templar",
    "titanic": "titanic",
    "traição": "betrayal",
    "triângulo amoroso": "love triangle",
    "tricô": "knitting",
    "tubarão": "shark",
    "tubarões": "sharks",
    "vikings": "vikings",
    "vilão": "villain",
    "vilões": "villains",
    "xamã": "shaman",
    "yoga": "yoga",
}

# right only when they are the whole request: in a sentence they often mean something else
TERMS_ALONE = {
    "abismo": "abyss",
    "academia": "academy",
    "avião": "airplane",
    "avó": "grandmother",
    "bicho": "animal",
    "bichos": "animals",
    "bolos": "cakes",
    "bruxo": "wizard",
    "ciúme": "jealousy",
    "contos": "short stories",
    "corrida": "running",
    "costura": "sewing",
    "criação de filhos": "parenting",
    "culinária": "cooking",
    "diário": "diary",
    "ditadura": "dictatorship",
    "doença": "illness",
    "enigma": "enigma",
    "escravidão": "slavery",
    "esperança": "hope",
    "evolução": "evolution",
    "farol": "lighthouse",
    "física": "physics",
    "fome": "hunger",
    "fotografia": "photography",
    "hábitos": "habits",
    "herdeira": "heiress",
    "hospício": "asylum",
    "infância": "childhood",
    "loucura": "madness",
    "lua": "moon",
    "luto": "grief",
    "mãe": "mother",
    "médico": "doctor",
    "medo": "fear",
    "mentira": "lies",
    "mentiras": "lies",
    "motivação": "motivation",
    "oração": "prayer",
    "padre": "priest",
    "pai": "father",
    "paixão": "passion",
    "perdão": "forgiveness",
    "peste": "plague",
    "pintura": "painting",
    "porco": "pig",
    "príncipe": "prince",
    "prisão": "prison",
    "quadrinhos": "comics",
    "receita": "recipe",
    "receitas": "recipes",
    "suspense": "suspense",
    "tráfico": "drug trafficking",
    "vício": "addiction",
}


def simplify(text: str) -> str:
    """Lowercase without accents, as people often type."""
    letters = unicodedata.normalize("NFD", text.lower())
    return "".join(letter for letter in letters if not unicodedata.combining(letter))


def only_words(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", simplify(text)))


IN_SENTENCES = {only_words(term): english for term, english in TERMS.items()}
WHOLE_REQUESTS = IN_SENTENCES | {only_words(term): english for term, english in TERMS_ALONE.items()}
# longer requests have enough context, and the extra word would weigh too much
MAX_WORDS_TO_FIX = 6
BOOKS_ABOUT = re.compile(r"^(?:(?:um |uns )?livros? (?:sobre|d[eoa]s?) )?(.*?)[\s.!?]*$")


def remove_introduction(text: str) -> str:
    """Only the subject of requests such as "livros sobre robôs"."""
    return BOOKS_ABOUT.match(simplify(" ".join(text.split())))[1]


def look_up(text: str) -> str | None:
    """The translation of requests with a single term, such as "robôs" or "livros sobre robôs"."""
    return WHOLE_REQUESTS.get(only_words(remove_introduction(text)))


def add_missing_terms(text: str, translation: str) -> str:
    """Append the terms that the translator lost in a short request: the search needs words, not grammar."""
    if len(text.split()) > MAX_WORDS_TO_FIX:
        return translation
    words = f" {only_words(text)} "
    found = translation.lower()
    # the start of the word is enough, so that "robotic" also counts for "robots"
    missing = [
        english
        for term, english in IN_SENTENCES.items()
        if f" {term} " in words and english[:5] not in found
    ]
    return " ".join([translation, *dict.fromkeys(missing)])


# titles stay as they are: in quotes, or with a capital letter in the middle of a sentence
TITLE = re.compile(r"""(["“][^"”]*["”]|(?<=[\w,] )Romances?\b)""")
# "fantasia com romance" asks for love, but "livro de romance policial" for a kind of novel
LOVE = re.compile(
    r"\b(de|com|sem|tem|tenha) romance(?=\s*(?:$|[.,;:!?)]|(?:e|ou|com|sem|para|pra|em|entre|que|mas)\b))",
    re.IGNORECASE,
)
LOVE_STORY = re.compile(r"\bromance(?= (?:entre|proibido)\b)", re.IGNORECASE)
NOVEL = re.compile(r"\bromance(s?)\b", re.IGNORECASE)


def replace_romance(text: str) -> str:
    """Write "romance", which the translator turns into "expansion" or "phantom", in other words.

    In Portuguese it is any novel, so it only becomes love when the words around it say so.
    """
    parts = TITLE.split(text)
    for i in range(0, len(parts), 2):  # the odd ones are the titles
        part = LOVE.sub(r"\1 amor", parts[i])
        part = LOVE_STORY.sub("livro de amor", part)
        parts[i] = NOVEL.sub(r"livro\1", part)
    return "".join(parts)
