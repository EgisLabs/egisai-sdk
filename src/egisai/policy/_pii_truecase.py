"""Case-robust name and place detection: truecase a copy for the NER model.

The bundled named-entity model (``en_core_web_lg``) learned from edited
prose, where names and places are capitalised. It leans on that signal
hard: ``My name is Jack`` is a PERSON, ``My name is jack`` is not. Users
do not type like newspapers, so a name written in lowercase inside an
otherwise normal sentence slipped through.

The fix is to hand the model a *truecased copy*: lowercase words that are
known first names, surnames or places get their first letter capitalised.
The copy is the same length as the original — only the case of one
character per word changes — so every span the model returns maps back
onto the original text unchanged, and it is still exactly one model pass.

Only words we have evidence for are touched, so the model's existing
false-positive behaviour on ordinary lowercase words (``kilin``,
``team``) is unaffected:

* an unambiguous first name (``sarah``, ``mohammed``) is capitalised;
* a first name that is also a common English word (``will``, ``may``,
  ``grace``, ``jack``) is capitalised only after a cue that announces a
  person (``my name is``, ``Mr``, ``email``, ``customer``) or when a known
  surname follows it — so ``car jack`` and ``I will go`` are untouched;
* a surname is capitalised only directly after a name we accepted
  (``jack smith``, ``Sarah connor``);
* a place is capitalised when it is unambiguous (``london``, ``germany``);
  places that are also common words (``nice``, ``reading``, ``turkey``)
  need a locative cue (``lives in``, ``based in``, ``from``).

Words glued to an email address, URL, path, handle or code are never
touched, so ``jack.smith@acme.com`` stays byte-identical and keeps its
own detector's span.
"""

from __future__ import annotations

import re
from functools import lru_cache

# ── Lexicons ──────────────────────────────────────────────────────────
#
# Lowercase. Deliberately common names only: the list is a recall aid
# for the model, not the detector — the model still decides. A name that
# is missing here is simply left in its original case (today's behaviour).

FIRST_NAMES: frozenset[str] = frozenset("""
aaron abby abdul abdullah abigail abraham adam adrian adriana ahmad ahmed aidan
aiden aisha alan albert alberto alejandro alex alexa alexander alexandra alexis
alfred ali alice alicia alison allison alyssa amanda amber amelia amir amit amy
ana andre andrea andreas andrew andy angela angelica anil anita ann anna anne
annie anthony antonio anya arjun arthur ashley asif aubrey audrey austin ava
barbara beatrice becky benjamin bernard beth bethany betty beverly bianca bob
bobby bradley brandon brenda brian brianna bridget brittany brooke bruce bryan
caitlin caleb cameron camila carla carlos carmen carol caroline carolyn
cassandra catherine cecilia charles charlie charlotte chen chloe chris christina
christine christopher cindy claire clara claudia colin connor craig cristina
crystal cynthia daisy dan dana daniel daniela danielle daria david debbie
deborah debra denise dennis derek diana diane diego dimitri dmitri dominic
donald donna doris dorothy dylan edward eileen elena eli elias elijah elizabeth
ella ellen elliot emily emma eric erica erik erin esther ethan eugene evan
evelyn fatima felipe felix fernando fiona francesca francesco francis francisco
frederick gabriel gabriela gabriella gary george gerald giovanni giulia gloria
gordon greg gregory hamza hana hannah hans harold harriet harrison hassan
heather helen helena henry hiroshi hugo hussein ian igor imran ingrid irene
isaac isabel isabella isabelle ivan jacob jacqueline jaime james jamie jane
janet janice jason javier jean jeffrey jennifer jenny jeremy jesse jessica
jesus jill jim joan joanna joe joel johann johanna john johnny jonathan jorge
jose joseph joshua juan judith judy julia julian julie juliet justin kamal
karen karim karl kate katherine kathleen kathryn katie kayla keith kelly kenneth
kevin khalid kim kimberly kyle laura lauren layla leah leila leo leon leonardo
lily linda lisa logan lorenzo louis louise luca lucas lucia lucy luis luke
madison mahmoud manuel marco marcus margaret maria mariam marie marina mario
marissa martha martin mary matteo matthew maya megan melanie melissa mia michael
michelle miguel mohamed mohammad mohammed monica muhammad nadia nancy naomi
natalia natalie nathan neil nicholas nicole nina noah nora oliver olivia omar
oscar pablo pamela patricia patrick paul paula pedro peter philip priya rachel
rafael rahul raj rajesh ralph ramon rana raquel rebecca rachael ricardo richard
rita robert roberto rohan roger ronald rosa ruth ryan sabrina samantha samuel
sandra sanjay santiago sara sarah scott sean sebastian sergei sergio shannon
sharon shirley simon sofia sonia sophia sophie stacy stella stephanie stephen
steven susan suzanne sylvia tanya teresa thomas timothy tina tyler valentina
valerie vanessa vera veronica victoria vikram vincent virginia vivian walter
wei william xavier yasmin yuki yusuf zachary zainab zara zoe
""".split())

#: First names that are also everyday English words. Capitalised only
#: with a person cue or a known surname after them.
AMBIGUOUS_FIRST_NAMES: frozenset[str] = frozenset("""
al amber angel april art august autumn bill bob buck bud carter chase chip
christian cole dale dawn dean destiny don drew duke earl ed eve faith frank
gene ginger glen grace guy harry hazel heather holly honey hope hunter iris
ivy jack jade jan jay jerry jimmy jordan joy june ken king lane lily mark
mason max may melody miles misty nick norm olive page parker pat pearl peg
penny poppy ray reed rich rob robin rod rose ruby rusty sage sandy sky stone
storm summer sunny sue taylor victor violet wade will wren
""".split())

SURNAMES: frozenset[str] = frozenset("""
abbott adams ahmed aguilar ali allen alvarez anderson andrews armstrong
bailey baker banks barnes bauer becker bell bennett bernard bianchi bishop
black boyd bradley brooks brown bryant burke burns butler campbell carlson
carroll carter castillo castro chan chang chapman chavez chen choi clark
clarke cohen cole coleman collins colombo connor cook cooper costa cox crawford
cruz cunningham daniels davidson davies davis dawson demir diaz dixon douglas
dubois duncan dunn durand edwards ellis esposito evans ferguson fernandez
ferrari fischer fisher fleming flores ford foster fox francis freeman garcia
gardner gibson gomez gonzalez gordon graham grant gray green greene griffin
gupta gutierrez hall hamilton hansen harper harris harrison hart hassan
hawkins hayes henderson henry hernandez hill hoffman hoffmann holmes howard
huang hudson hughes hunt hussain ivanov jackson james jansen jenkins jensen
jimenez johnson johnston jones jordan kaya kelly kennedy khan kim king knight
kowalski kumar lambert lane larsen laurent lawrence lee lefebvre lewis li lin
liu lopez lynch marino marshall martin martinez mason matthews mcdonald meyer
miller mills mitchell moore morales moreau moreno morgan morris murphy murray
myers nakamura nelson newman nguyen nichols novak nowak obrien oconnor olsen
olson ortiz owens palmer park parker patel patterson payne perez perry peters
peterson petrov phillips pierce popov porter powell price ramirez ramos reed
reid reyes reynolds rice richards richardson riley rivera roberts robertson
robinson rodriguez rogers romano romero rose ross rossi ruiz russell russo
ryan sanchez sanders santos sato schmidt schneider schulz scott sharma shaw
silva simmons simpson singh smith snyder sokolov spencer stewart stone sullivan
suzuki takahashi tanaka taylor thomas thompson torres tran turner wagner walker
wallace walsh wang ward warren washington watanabe watson weber webb wells
west wheeler white williams williamson wilson wood woods wright wu yamamoto
yang yilmaz young zhang zhao zhou
""".split())

PLACES: frozenset[str] = frozenset("""
afghanistan albania algeria argentina armenia australia austria azerbaijan
bahrain bangladesh belarus belgium bolivia bosnia brazil bulgaria cambodia
cameroon canada colombia croatia cyprus czechia denmark ecuador egypt england
estonia ethiopia finland france germany ghana greece guatemala honduras
hungary iceland indonesia iran iraq ireland israel italy japan kazakhstan
kenya kuwait latvia lebanon libya lithuania luxembourg malaysia malta mexico
moldova mongolia morocco mozambique myanmar nepal netherlands nigeria norway
oman pakistan palestine panama paraguay peru philippines poland portugal
qatar romania russia rwanda scotland senegal serbia singapore slovakia
slovenia somalia spain sudan sweden switzerland syria taiwan tanzania thailand
tunisia uganda ukraine uruguay uzbekistan venezuela vietnam wales yemen zambia
zimbabwe
amsterdam athens atlanta auckland baghdad bangkok barcelona beijing beirut
berlin bogota boston brisbane brussels bucharest budapest cairo calgary
chicago copenhagen dallas delhi denver doha dubai dublin edinburgh frankfurt
geneva glasgow hamburg helsinki houston istanbul jakarta jeddah johannesburg
karachi kyiv kiev lagos lahore lisbon liverpool london madrid manchester
manila marseille melbourne miami milan montreal moscow mumbai munich nairobi
naples oslo ottawa paris perth philadelphia prague riyadh rome rotterdam
seattle seoul shanghai singapore stockholm sydney tehran tokyo toronto
vancouver vienna warsaw zurich
""".split())

#: Places that are also common words. Capitalised only after a locative cue.
AMBIGUOUS_PLACES: frozenset[str] = frozenset("""
bath chad china cork derby georgia guinea india jersey jordan mobile nice
orange phoenix reading split turkey victoria
""".split())

#: Short place forms that are written in capitals ("UK", "NYC").
PLACE_ABBREVIATIONS: frozenset[str] = frozenset("""
uk us usa uae ksa eu nyc la sf dc gb
""".split())


def is_known_place(word: str) -> bool:
    """Whether ``word`` (any case) is a place in the lexicons above."""
    key = word.lower()
    return key in PLACES or key in AMBIGUOUS_PLACES or key in PLACE_ABBREVIATIONS


# ── Cues ─────────────────────────────────────────────────────────────
#
# Two strengths. A *strong* cue says outright that a name follows
# ("my name is", "Mr"); a *medium* cue makes a person likely (a greeting,
# a verb you do to a person, a role). Ambiguous names that are also
# auxiliary verbs or very common nouns ("will", "may", "bill") need a
# strong cue: "Thanks, will do", "the customer may cancel" and "email
# bill to finance" must stay as they are.

_TITLE_WORDS = frozenset({"mr", "mrs", "ms", "miss", "mx", "dr", "prof", "sir", "madam"})

#: Strong phrase cues, as the (lowercased) last one or two words before
#: the token. ``"name"`` counts only when a colon follows it.
_STRONG_PHRASES = frozenset({
    ("name", "is"),
    ("i", "am"),
    ("this", "is"),
})
_STRONG_WORDS = frozenset({"i'm", "im", "name's"}) | _TITLE_WORDS

_MEDIUM_WORDS = frozenset("""
dear hi hello hey thanks thank email e-mail emailed call phone text texted
ask asked tell told ping message messaged contact contacted meet met invite
invited notify remind cc customer client patient employee applicant member
colleague manager boss friend brother sister son daughter wife husband mother
father mom mum dad uncle aunt cousin nephew niece tenant landlord student
teacher
""".split())

#: Ambiguous names that read as a verb or a common noun after a medium cue.
_NEEDS_STRONG_CUE = frozenset({"will", "may", "bill", "hope", "rose", "sue", "drew", "rob", "can"})

#: Locative cue words for ambiguous places.
_PLACE_CUE_WORDS = frozenset("""
in from near based located lives live living moved visiting visit
""".split())

# ── Tokenising ───────────────────────────────────────────────────────

#: A lowercase alphabetic word (optionally with one inner apostrophe,
#: ``o'brien`` / ``jack's``) that is not glued to an email address, URL,
#: path, handle or code: no word character, ``@``, ``/``, ``\\``, ``_``,
#: ``-``, ``#`` or ``.`` directly before it, and none of ``\w @ / \\ -``
#: or a ``.`` followed by a word character directly after it.
_WORD_RE = re.compile(
    r"(?<![\w@/\\.\-#'])([a-z]+(?:'[a-z]+)?)(?![\w@/\\\-']|\.\w)"
)
#: Any word, for finding the previous one(s).
_ANY_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\-]*")
#: A sentence boundary: terminal punctuation followed by whitespace, or a
#: newline. A full stop after a title abbreviation ("Mr. ") is not one.
_BOUNDARY_RE = re.compile(r"[.!?](?=\s)|\n")

#: Texts longer than this skip the memo (long documents are chunked by
#: the caller and rarely repeat verbatim).
_CACHE_MAX_TEXT = 4096


def _lookup(token: str) -> str:
    """The lexicon key for a token: possessive ``'s`` dropped."""
    if token.endswith("'s"):
        return token[:-2]
    return token


def _prev_words(text: str, start: int, n: int = 2) -> list[str]:
    """The ``n`` words before ``start`` in the same sentence, lowercased."""
    lo = max(0, start - 64)
    window = text[lo:start]
    cut = -1
    for b in _BOUNDARY_RE.finditer(window):
        if window[b.start()] == ".":
            word = _ANY_WORD_RE.findall(window[: b.start()])
            if word and word[-1].lower() in _TITLE_WORDS:
                continue
        cut = b.end()
    if cut >= 0:
        window = window[cut:]
    return [w.lower() for w in _ANY_WORD_RE.findall(window)][-n:]


def _cue_strength(text: str, start: int) -> int:
    """2 = strong person cue, 1 = medium, 0 = none."""
    prev = _prev_words(text, start, 2)
    if not prev:
        return 0
    last = prev[-1]
    if last in _STRONG_WORDS:
        return 2
    if last == "name" and ":" in text[max(0, start - 3):start]:
        return 2
    if len(prev) == 2 and (prev[0], prev[1]) in _STRONG_PHRASES:
        return 2
    if last in _MEDIUM_WORDS:
        return 1
    return 0


def _has_place_cue(text: str, start: int) -> bool:
    prev = _prev_words(text, start, 2)
    return bool(prev) and prev[-1] in _PLACE_CUE_WORDS


def _accept_first_name(key: str, text: str, start: int, surname_follows: bool) -> bool:
    if key in FIRST_NAMES and key not in AMBIGUOUS_FIRST_NAMES:
        return True
    if key not in AMBIGUOUS_FIRST_NAMES:
        return False
    if surname_follows and key not in _NEEDS_STRONG_CUE:
        return True
    cue = _cue_strength(text, start)
    if key in _NEEDS_STRONG_CUE:
        return cue >= 2
    return cue >= 1


def _truecase(text: str) -> str:
    matches = list(_WORD_RE.finditer(text))
    if not matches:
        return text
    out = list(text)
    changed = False
    prev_end = -1
    prev_was_name = False
    for idx, m in enumerate(matches):
        token = m.group(1)
        key = _lookup(token)
        start = m.start(1)
        # A "first name + surname" pair must be separated by spaces only.
        adjacent = prev_end >= 0 and text[prev_end:start].strip(" ") == ""
        nxt = matches[idx + 1] if idx + 1 < len(matches) else None
        surname_follows = (
            nxt is not None
            and text[m.end(1):nxt.start(1)].strip(" ") == ""
            and _lookup(nxt.group(1)) in SURNAMES
        )
        is_name = _accept_first_name(key, text, start, surname_follows) or (
            adjacent
            and prev_was_name
            and (key in SURNAMES or key in FIRST_NAMES)
        )
        is_place = not is_name and (
            (key in PLACES and key not in AMBIGUOUS_PLACES)
            or (key in AMBIGUOUS_PLACES and _has_place_cue(text, start))
        )
        if is_name or is_place:
            out[start] = token[0].upper()
            changed = True
        prev_end, prev_was_name = m.end(1), is_name
    if not changed:
        return text
    return "".join(out)


@lru_cache(maxsize=512)
def _truecase_cached(text: str) -> str:
    return _truecase(text)


def truecase_for_ner(text: str) -> str:
    """Return ``text`` with known lowercase names and places capitalised.

    Same length and identical everywhere except the first letter of the
    words it recognised, so offsets returned by a model run on the result
    are valid offsets into ``text``. Never raises.
    """
    if not text or not any("a" <= ch <= "z" for ch in text):
        return text
    try:
        if len(text) <= _CACHE_MAX_TEXT:
            return _truecase_cached(text)
        return _truecase(text)
    except Exception:  # noqa: BLE001 — a recall aid must never break detection
        return text


def was_truecased(text: str, start: int, end: int) -> bool:
    """Whether ``truecase_for_ner`` changed any letter in ``text[start:end]``."""
    if start >= end:
        return False
    original = text[start:end]
    if original != original.lower():
        # Already has capitals; the lowercase-span rule doesn't apply.
        return False
    return truecase_for_ner(text)[start:end] != original
