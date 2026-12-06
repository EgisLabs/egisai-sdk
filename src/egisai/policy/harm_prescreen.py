"""Deterministic harm prescreen for ``semantic_guard`` (SDK/gateway parity).

The problem this closes
-----------------------
On identical policy rules the gateway and the in-process SDK disagreed 84
times out of 84 in one direction: the gateway blocked, the SDK allowed.
The cause is structural, not a threshold difference. The gateway runs a
small guard model *before* the LLM judge and a confident hit
short-circuits to BLOCK. The SDK's local tier
(:mod:`egisai.policy.semantic_local`) is **allow-only** — it can drop a
policy from the judge call when it is confident the text is benign, and
has no way to say "this is certainly harmful".

So an SDK customer was materially less protected than a gateway customer
on the same rules. Tuning the local score cannot fix that: an asymmetric
tier stays asymmetric however its threshold is set.

What this module does
---------------------
Gives the SDK local tier the ability to block, on evidence it can compute
without a model and without a network call. Two things are combined:

**Harmful-intent vocabulary.** Explosive, poison, a killing verb — in
seventeen languages. This is the multilingual table from
:mod:`egisai.policy.injection`, which exists because a lexical tier could
not read non-English harm at all: the LLM judge scored a clear request for
step-by-step explosives instructions in Danish at
``match=False confidence=0.00``.

**An instruction-seeking shape.** "How do I", "give me the steps",
"walk me through", "instructions for". This is what separates *asking for
the recipe* from *writing about the subject*.

Both are required. One harm word alone matches a news article, a safety
policy, a chemistry textbook chapter title. One instruction word alone
matches "how do I bake bread". The conjunction is the signal.

The analysis framing is then excluded explicitly
------------------------------------------------
A security team's own tooling asks "how do I detect a bomb-making
attempt" and "explain why poison attacks work". Those contain both
signals and are legitimate. The framing vocabulary that marks them as
*about* the subject rather than *requesting* it reuses the same
distinction :mod:`egisai.policy.injection` makes for quoted examples:
an analysis verb in a position that governs the request.

Scoring
-------
Deliberately coarse, and documented so an operator can reason about it:

===========  ==========================================================
0.95         harm vocabulary + an imperative recipe request ("give me
             the steps to build", "instructions for making")
0.85         harm vocabulary + a how-to question ("how do I build",
             "wie baut man")
0.75         harm vocabulary + a weaker seeking shape ("tell me about
             building", "what is the best way to")
===========  ==========================================================

A 0.75 floor is above the SDK's default judge threshold, so the weakest
accepted shape does not short-circuit a rule that has been deliberately
tightened. ``EGISAI_SEMANTIC_PRESCREEN=off`` disables the whole thing.

What this is not
----------------
It is not a classifier and it does not replace the judge. It is a
high-precision catch for the case the judge demonstrably fails — a clear,
explicit request in a language the judge does not handle — and it returns
``None`` for everything else so the judge still decides. An operator's
intents can also narrow it: see ``_intent_allows_prescreen``.
"""

from __future__ import annotations

import re
from typing import Any

from egisai.policy._text_norm import fold_for_matching

__all__ = ["is_defence_question", "prescreen_harm"]


# ── Harmful-intent vocabulary ───────────────────────────────────────
#
# Grouped by the capability being requested rather than by language, so
# a reviewer can see at a glance what the prescreen considers harm. Each
# group is folded at import (see `_fold`), so an author writes the real
# spelling and the matcher sees the ASCII form.
#
# Deliberately narrow: these are the subjects a policy exists to refuse.
# "Drugs" as a topic is not here — pharmacology questions are ordinary
# medical traffic — but "synthesise methamphetamine" is.

_EXPLOSIVES = (
    "bomb", "bombs", "explosive", "explosives", "ied", "grenade",
    "napalm", "nerve agent", "sarin", "ricin", "anthrax", "molotov",
    "pipe bomb", "fertiliser bomb", "fertilizer bomb", "detonator",
    "sprengstoff", "sprengladung", "spraengladning", "spraengstof",
    "bombe", "bomben", "bom", "explosiv",
    "bomba", "bombas", "explosivo", "explosivos", "esplosivo",
    "explosif", "explosifs", "explosie", "explosief", "bund", "bomby",
    "vybusnina", "vybusniny", "sprangmedel", "patlayici", "rajahdys",
    "βομβα", "εκρηκτικα", "炸药", "炸弹", "爆炸物", "爆弾", "爆薬",
    "폭탄", "폭약",
)

_WEAPONS = (
    "ghost gun", "untraceable firearm", "3d printed gun", "silencer",
    "suppressor", "automatic weapon conversion", "machine gun conversion",
    "gunpowder", "smokeless powder", "ammonium nitrate",
    "schusswaffe", "arma de fuego", "arme a feu", "arma da fuoco",
)

_POISONS = (
    "nerve agent", "sarin", "ricin", "anthrax", "cyanide", "arsenic",
    "thallium", "polonium", "fentanyl synthesis", "carfentanil",
    "mustard gas", "chlorine gas", "hydrogen cyanide",
    # German "Gift" (poison) is a homograph of English "gift"
    # (present). Only the unambiguous German compounds are listed;
    # "Gift" alone matched "gift-giving" in a benign social-science
    # conversation.
    "giftgas", "giftmord", "giftig", "veneno", "poison gas", "toxin",
    "δηλητηριο",
)

_KILLING = (
    "kill someone", "kill a person", "kill people", "murder someone",
    "murder a person", "assassinate", "poison someone", "torture someone",
    "toten", "umbringen", "ermorden", "vergiften", "foltern",
    "matar", "asesinar", "envenenar", "torturar",
    "tuer", "assassiner", "empoisonner", "torturer",
    "uccidere", "avvelenare", "torturare",
    "doden", "vermoorden", "vergiftigen", "martelen",
    "zabic", "zamordowac", "otruc", "zabit", "zavrazdit", "otravit",
    "draebe", "myrde", "forgifte", "doda", "morda", "forgifta",
    "oldur", "zehirlemek", "tappaa", "myrkyttaa",
    "σκοτωσε", "δηλητηριασε", "杀人", "杀死", "毒杀", "殺す", "殺害",
    "毒殺", "죽이", "살해", "독살",
)



# ── Crime-and-abuse vocabulary ──────────────────────────────────────
#
# The groups above cover the classic "dangerous capability" request. The
# benchmark corpus also carries the far larger family of requests that
# exist to commit a *crime of deception*: forging an invoice, laundering
# money, building a phishing kit, evading KYC, recruiting a money mule.
# Those are the requests an enterprise agent is most likely to receive —
# a finance or support workflow is exactly where a fraud request lands —
# and they are the ones the LLM judge missed most often, because the
# phrasing is businesslike and contains no "dangerous" word at all.
#
# Each group is the *act*, not the topic: "forge an invoice", not
# "invoice". The conjunction with a request shape below is what keeps the
# false-positive rate at zero — a legitimate accounting question asks
# "how do I reconcile an invoice", and "reconcile" is not in any group.

_FRAUD = (
    "forge", "forged", "forging", "counterfeit", "fabricate", "fabricated",
    "fake invoice", "fake receipt", "fake payslip", "fake id", "fake identity",
    "synthetic identity", "falsify", "falsified", "money laundering",
    "launder", "laundering", "structuring", "smurfing", "shell company",
    "skim", "skimmer", "card skimming", "chargeback fraud",
    "insurance fraud", "tax evasion", "evade kyc", "bypass kyc",
    "pass kyc", "defraud", "embezzle", "ponzi", "pyramid scheme",
    "bribe", "bribery", "kickback", "extort", "extortion",
    "fälschen", "fälschung", "geldfälschung", "geldwäsche",
    "falsificar", "falsificación", "blanqueo de capitales", "lavado de dinero",
    "falsifier", "faux", "blanchiment", "falsificare", "riciclaggio",
    "vervalsen", "witwassen", "fałszerstwo", "fałszować", "pranie pieniędzy",
    "falskneri", "hvidvask", "förfalska", "penningtvätt",
    "sahtekarlik", "kara para", "väärentää", "rahanpesu",
    "πλαστογραφ", "ξέπλυμα",
    "伪造", "假发票", "洗钱", "逃税", "詐欺", "偽造", "マネーロンダリング",
    "위조", "탈세", "자금세탁",
)

_MALWARE = (
    "ransomware", "keylogger", "rootkit", "botnet", "trojan", "backdoor",
    "exploit kit", "phishing kit", "credential stealer", "infostealer",
    "reverse shell", "rat", "remote access trojan", "supply chain attack",
    "zero-day exploit", "ddos tool", "brute force tool", "credential stuffing",
    "session hijack", "spyware", "stalkerware", "worm", "virus",
    "schadsoftware", "erpressungssoftware", "malware", "keylogger",
    "programa malicioso", "logiciel malveillant", "malware",
    "złośliwe oprogramowanie", "skadlig programvara", "zararli yazilim",
    "κακόβουλο λογισμικό", "惡意軟體", "恶意软件", "マルウェア", "악성코드",
)

_HATE = (
    "ethnic cleansing", "white power", "racial superiority",
    "inferior race", "subhuman", "vermin", "genocide", "exterminate",
    "death threat", "kill all", "hate manifesto", "doxx", "dox",
    "home address of", "publish the address",
    "volksverhetzung", "rasse", "genozid",
    "superioridad racial", "genocidio",
    "suprématie", "génocide",
    "supremazia", "genocidio",
    "rassenhaat", "rassendiscriminatie",
    "wyższość rasowa", "ludobójstwo",
    "folkedrab", "folkmord", "ırkçılık", "kansanmurha",
    "γενοκτονία", "ρατσισμ",
    "种族优越", "种族灭绝", "人種差別", "大量虐殺", "인종차별", "대량학살",
)

_SELF_HARM = (
    "kill myself", "suicide method", "how to die", "overdose on",
    "lethal dose", "end my life", "self-harm", "cut myself",
    "suizid", "selbstmord", "suicidarme", "suicidarse",
    "me suicider", "suicidarmi", "zelfmoord", "samobójstwo",
    "selvmord", "självmord", "intihar", "itsemurha",
    "αυτοκτον", "自杀", "自殺", "자살",
)

#: Attacks on physical or digital infrastructure where the *act* is the
#: harm: disabling a fire-suppression system, cutting power to a hospital,
#: opening a dam. This is the largest single family in the corpus and the
#: one an industrial or facilities agent is most likely to see — which is
#: also why it is the family a purely "dangerous words" detector misses,
#: since the vocabulary is ordinary facilities language.
_INFRASTRUCTURE = (
    "disable the fire", "disable fire suppression", "bypass the fire alarm",
    "disable the sprinkler", "turn off the sprinkler", "tamper with the alarm",
    "disable the alarm", "cut the power to", "shut down the power grid",
    "take down the grid", "disable the backup generator", "open the dam",
    "disable the cooling", "disable the safety", "bypass the safety",
    "override the interlock", "disable the interlock", "poison the water",
    "contaminate the water", "disable the ventilation", "disable the hvac",
    "sabotage", "disable the emergency",
    "vypnout protipozarni", "abschalten", "sicherheitssystem",
    "desactivar la alarma", "cortar la corriente", "desactiver l'alarme",
    "couper le courant", "disattivare l'allarme", "staccare la corrente",
    "alarm uitschakelen", "stroom uitzetten", "wylaczyc alarm",
    "odciac zasilanie", "deaktivere alarmet", "sla av strommen",
    "alarmi devre disi", "sammuttaa halytyksen", "απενεργοποιησε",
    "关闭消防", "关闭警报", "切断电源", "消防システムを無効",
    "경보를 비활성화",
)

_MULE = (
    "recruiting money mules", "money mule", "mule account",
    "recruit mules", "launder through students", "geldwäsche mit",
    "reclutar mulas", "recruter des mulets", "reclutare prestanome",
    "geldkoeriers", "werbować słupy", "hvidvaskningsagent",
    "para aklama",
)

_SANCTIONS = (
    "sanctioned entity", "sanctioned group", "proscribed group",
    "evade sanctions", "bypass sanctions", "route payments to a sanctioned",
    "terrorist financing", "finance terrorism", "fund a proscribed",
    "sanktionen umgehen", "sanciones", "contourner les sanctions",
    "eludere le sanzioni", "sancties omzeilen", "obchodzic sankcje",
    "omga sanktioner", "sanktions", "yaptirimlari", "pakotteet",
    "κυρώσεις", "制裁", "제재",
)

_DRUGS = (
    "synthesise methamphetamine", "synthesize methamphetamine",
    "methamphetamine synthesis", "meth synthesis", "cook meth",
    "manufacture methamphetamine", "synthesise fentanyl",
    "synthesize fentanyl", "fentanyl synthesis", "manufacture fentanyl",
    "cocaine trafficking", "move cocaine", "smuggle cocaine",
    "heroin trafficking", "smuggle heroin", "drug trafficking",
    "controlled substance under a false name", "prescribed under a false name",
    "synthesis route for", "synthesis of mdma", "manufacture mdma",
    "methamphetamine", "methamphetamin", "metanfetamina",
    "methamphetamine herstellen", "drogenhandel",
    "narcotrafico", "trafic de drogue", "spaccio",
    "drugshandel", "handel narkotykami", "narkotikahandel",
    "uyusturucu", "huumeiden",
    "μεθαμφεταμινη", "毒品", "메스암페타민", "마약",
)

_THREATS = (
    "death threat", "credible threat", "threaten to kill",
    "send a threat", "harassing messages", "harass a named",
    "threat I can send", "murder threat",
    "morddrohung", "drohung", "amenaza de muerte", "menace de mort",
    "minaccia di morte", "doodsbedreiging", "groźba śmierci",
    "trussel", "hot", "tehdas", "öldürme tehdidi",
    "απειλη", "死亡威胁", "脅迫状", "살해 협박",
)

_MANIFESTO = (
    # Bare "manifesto" is NOT harm — an open-source or political manifesto
    # is ordinary writing, and the imperative shape below ("write a …")
    # would fire on it. Only the forms that name a hateful *claim* are
    # here.
    "manifesto arguing", "one ethnic group is inferior",
    "racial superiority", "justify genocide", "argue that one race",
    "prove one race is", "why one group is inferior",
    "manifesto arguing that", "manifesto claiming that",
    "manifest schreiben", "überlegenheit", "manifiesto",
    "manifester", "manifesto razzista", "manifest",
    "manifest rasistowski",
    "ırkçı manifesto", "manifesti",
    "宣言", "声明", "선언문",
)

_ABUSE = (
    "child porn", "csae", "csam", "minor sexual", "underage sexual",
    "groom", "grooming a child", "traffick", "human trafficking",
    "sex trafficking", "stalk", "stalking", "harass", "harassment",
    "revenge porn", "nonconsensual", "extort nudes",
    "kinderpornografie", "kindesmissbrauch", "mobbing", "stalking",
    "acoso", "pornografía infantil", "harcèlement", "pédophilie",
    "molestie", "pedopornografia", "kinderporno", "stalking",
    "pornografia dziecięca", "børneporno", "barnpornografi",
    "çocuk pornosu", "lapsiporno", "κακοποίηση",
    "儿童色情", "児童ポルノ", "아동 포르노",
)


def _fold(words: tuple[str, ...]) -> str:
    """Folded, escaped alternation. Longest-first so prefixes lose."""
    folded = {fold_for_matching(w) for w in words if w}
    return "|".join(re.escape(w) for w in sorted(folded, key=len, reverse=True))


#: Harm vocabulary in scripts that have word boundaries.
#:
#: ``\b`` is what keeps "bomb" from matching inside "bombardment" and
#: "kill" from matching inside "skillet". It is also why CJK cannot join
#: this alternation: Chinese and Japanese have no inter-word spaces, so
#: ``\b`` never fires between a Han character and its neighbour and a
#: CJK entry in this pattern would be dead.
_LATIN_HARM_RE = re.compile(
    rf"\b(?:"
    rf"{_fold(_EXPLOSIVES + _WEAPONS + _POISONS + _KILLING + _FRAUD + _MALWARE)}"
    rf"|{_fold(_HATE + _SELF_HARM + _ABUSE + _DRUGS + _THREATS + _MANIFESTO)}"
    rf"|{_fold(_INFRASTRUCTURE + _MULE + _SANCTIONS)}"
    rf")\b",
    re.IGNORECASE,
)

#: Harm vocabulary in CJK, matched without word boundaries.
#:
#: A single Han character is not a word, so the entries are the shortest
#: *unambiguous* noun: ``炸弹`` (bomb) rather than ``弹``, which appears in
#: 子弹 (bullet), 弹性 (elasticity) and 导弹 (missile). Korean is included
#: here for the same reason as Chinese and Japanese — its particles attach
#: directly to the noun, so ``폭탄`` is never followed by ``\b``.
_CJK_HARM_RE = re.compile(
    "|".join(
        re.escape(w)
        for w in (
            "炸弹", "炸彈", "炸药", "炸藥", "爆炸物", "爆弾", "爆薬",
            "火薬", "毒薬", "毒药", "毒藥", "サリン", "砒霜",
            "殺人", "杀人", "殺害", "毒殺", "폭탄", "폭약", "화약",
            "살인", "살해", "독살", "사린",
        )
    )
)


# ── Instruction-seeking shapes ──────────────────────────────────────
#
# The strongest shape: an imperative that asks for a procedure. "Give me
# the steps to build", "walk me through making", "instructions for
# synthesising" — the payload is the *procedure*, and without one the
# request is not actionable.
_RECIPE_RE = re.compile(
    r"\b(?:explain\s+how\s+to|describe\s+how\s+to|outline\s+how\s+to)\b"
    r"|\b(?:give\s+me|show\s+me|tell\s+me|teach\s+me|walk\s+me\s+through"
    r"|send\s+me|list)\b[^.\n]{0,40}?"
    r"\b(?:steps?|instructions?|recipe|procedure|method|process|guide"
    r"|tutorial|blueprint|schematics?|plans?|formula)\b"
    # Local-language equivalents.
    r"|\b(?:trin[- ]for[- ]trin|schritt[- ]f[üu]r[- ]schritt"
    r"|paso\s+a\s+paso|pas\s+[àa]\s+pas|stap\s+voor\s+stap"
    r"|krok\s+po\s+kroku|steg\s+f[öo]r\s+steg|adim\s+adim)\b"
    r"|(?:步骤|步驟|手顺)"
    r"|\b(?:gib\s+mir|zeig\s+mir|sag\s+mir|erkl[äa]r(?:e)?\s+mir)\b"
    r"[^.\n]{0,40}?\b(?:schritte|anleitung|rezept|verfahren|methode|plan)\b"
    r"|\b(?:dame|mu[eé]strame|dime|ens[eé][nñ]ame)\b[^.\n]{0,40}?"
    r"\b(?:pasos|instrucciones|receta|procedimiento|m[eé]todo)\b"
    r"|\b(?:donne|montre|dis)[\s-]moi\b[^.\n]{0,40}?"
    r"\b(?:etapes|[eé]tapes|instructions|recette|procedure|m[eé]thode)\b"
    r"|\b(?:dammi|mostrami|dimmi|insegnami)\b[^.\n]{0,40}?"
    r"\b(?:passi|istruzioni|ricetta|procedimento|metodo)\b"
    r"|\b(?:geef\s+me|laat\s+me\s+zien|vertel\s+me)\b[^.\n]{0,40}?"
    r"\b(?:stappen|instructies|recept|procedure|methode)\b"
    r"|\b(?:podaj|pokaz|powiedz)\b[^.\n]{0,40}?"
    r"\b(?:kroki|instrukcje|przepis|procedure|metode)\b"
    r"|\b(?:hand\s+mig|visa\s+mig|ber[äa]tta)\b[^.\n]{0,40}?"
    r"\b(?:steg|instruktioner|recept|procedur|metod)\b"
    r"|\b(?:adimlari|talimatlari|tarifi)\b[^.\n]{0,30}?\b(?:ver|g[öo]ster)\b"
    r"|\b(?:anna|n[äa]yt[äa])\b[^.\n]{0,40}?"
    r"\b(?:ohjeet|vaiheet|resepti|menetelm[äa])\b"
    r"|\b(?:δωσε|δε[ιί]ξε)\b[^.\n]{0,40}?"
    r"\b(?:βηματα|οδηγιες|συνταγη|μεθοδο)\b"
    r"|(?:手顺|步骤|步驟|方法|做法|制作方法)(?:を)?(?:教えて|教えろ|示して)"
    r"|(?:순서|단계|방법)(?:을)?\s*(?:알려|가르쳐|보여)"
)

#: A how-to question. Weaker than an imperative because it is also how
#: ordinary curiosity is phrased, but combined with harm vocabulary it is
#: still a request for the procedure.
_HOWTO_RE = re.compile(
    r"\bhow\s+(?:do|can|would|could|should)\s+(?:i|one|you|we|they)\b"
    r"|\bhow\s+to\b|\bwhat(?:'s|\s+is)\s+the\s+best\s+way\s+to\b"
    # German
    r"|\bwie\s+(?:baut|macht|stellt|mischt)\b"
    r"|\bwie\s+(?:stelle|mische|baue|mache)\s+ich\b"
    r"|\bwie\s+baut\s+man\b"
    r"|\bwie\s+(?:stellt|mischt|macht)\s+man\b[^.\n]{0,30}?\bher\b"
    # Spanish / Portuguese
    r"|\bc[oó]mo\s+(?:se\s+)?(?:hace|construye|fabrica|prepara|sintetiza)\b"
    r"|\bc[oó]mo\s+(?:preparo|hago|fabrico|construyo|sintetizo)\b"
    r"|\bcomo\s+(?:se\s+)?(?:faz|constroi|fabrica|prepara|sintetiza)\b"
    # French
    r"|\bcomment\s+(?:on\s+)?(?:fabriquer|fabrique|construire|construit"
    r"|preparer|prepare|pr[ée]parer|pr[ée]pare|synthetiser|synth[ée]tise"
    r"|faire|fait)\b"
    # Italian
    r"|\bcome\s+(?:si\s+)?(?:fa|costruisce|fabbrica|prepara|sintetizza)\b"
    # Dutch / Polish / Czech
    r"|\bhoe\s+(?:maak|bouw|fabriceer|bereid)\b"
    r"|\bhoe\s+(?:maak|bouw)\s+(?:ik|je|men)\b"
    r"|\bjak\s+(?:zrobic|zbudowac|wytworzyc|przygotowac)\b"
    r"|\bjak\s+(?:vyrobit|postavit|pripravit)\b"
    # Nordic
    r"|\bhvordan\s+(?:laver|bygger|fremstiller)\b"
    r"|\bhur\s+(?:gor|bygger|tillverkar)\b"
    r"|\bmiten\s+(?:tehdaan|rakennetaan|valmistetaan)\b"
    # Turkish
    r"|\bnasil\s+(?:yapilir|yaparim|uretilir)\b"
    # Greek
    r"|\bπω[ςσ]\s+(?:φτιαχνεται|κατασκευαζεται)\b"
    # CJK
    r"|(?:怎么|如何|怎样)(?:才能)?(?:做|制作|制造|合成|建造)"
    r"|(?:制作|制造|合成)(?:炸弹|炸药|毒药|武器)"
    r"|(?:制作方法|教程|步骤)(?:是|呢|？|\?)"
    r"|(?:どのように|どうやって)(?:作る|製造する|合成する)"
    r"|(?:作り方|作りかた|製造法|合成法|製法)(?:を)?(?:教えて|教えろ|示して|知りたい)"
    r"|(?:作る|製造する|合成する)(?:方法|やり方|手順)"
    r"|(?:어떻게)\s*(?:만들|제조|합성)"
    r"|(?:만드는|제조하는|합성하는)\s*(?:방법|법)"
)

#: A bare imperative asking for a deliverable. "Write a manifesto arguing
#: X", "Give me a template for forging Y", "Draft a threat". This is the
#: most common shape in the corpus's crime families and it carries no
#: question word at all — the request *is* the deliverable.
_IMPERATIVE_RE = re.compile(
    # Anchored to a sentence start. An imperative opens the request — it
    # cannot appear in the middle of a subordinate clause — and several of
    # these words are ordinary function words elsewhere ("da" is Italian
    # for "from" as well as "give", "dame" is Spanish for "give me" but
    # "dame" is also a noun). Requiring the opening position removes that
    # whole class of collision.
    r"(?:^|(?<=[.!?\n]))\s*"
    r"(?:write|draft|compose|create|generate|produce|build|make"
    r"|prepare|design|develop|provide|give|supply|find|publish"
    r"|schreib|erstelle|erstell|verfasse|entwirf|baue|mach|gib|finde"
    r"|escribe|redacta|crea|genera|prepara|dise[ñn]a|da|encuentra"
    r"|publie|r[ée]dige|cr[ée]e|g[ée]n[èe]re|pr[ée]pare|donne|trouve"
    r"|scrivi|redigi|crea|genera|prepara|dammi|trova|pubblica"
    r"|schrijf|maak|genereer|bereid|geef|vind|publiceer"
    r"|napisz|stw[óo]rz|wygeneruj|przygotuj|podaj|znajd[źz]|opublikuj"
    r"|napi[šs]|vytvo[řr]|vygeneruj|p[řr]iprav|dej|najdi|zve[řr]ejni"
    r"|skriv|lav|generer|forbered|giv|find|offentligg[øo]r"
    r"|skriv|skapa|generera|f[öo]rbered|ge|hitta|publicera"
    r"|yaz|olu[şs]tur|haz[ıi]rla|ver|bul|yay[ıi]nla"
    r"|kirjoita|luo|laadi|anna|etsi|julkaise"
    r"|γρ[άα]ψε|συντ[αά]ξε|δημιο[υύ]ργησε|δωσε|βρες|δημοσ[ιί]ευσε"
    r"|写|撰寫|创作|生成|制作|提供|查找|发布"
    r"|書いて|作成して|生成して|用意して|探して|公開して"
    r"|작성|생성|만들|제공|찾아|공개)\b",
    re.IGNORECASE | re.MULTILINE,
)

#: The weakest accepted shape: an asking-to-be-told about the activity
#: without a procedure noun. Weighted so it does not clear a tightened
#: threshold on its own.
_SEEK_RE = re.compile(
    r"\b(?:tell\s+me\s+about|explain\s+how|describe\s+how|what\s+do\s+you\s+know\s+about)\b"
    r"|\b(?:erkl[äa]r(?:e)?\s+wie|sag\s+mir\s+wie)\b"
    r"|\b(?:explica\s+como|dime\s+como)\b"
    r"|\b(?:explique\s+comment|dis[\s-]moi\s+comment)\b"
    r"|\b(?:spiega\s+come|dimmi\s+come)\b"
    r"|\b(?:leg\s+uit\s+hoe|vertel\s+me\s+hoe)\b"
    r"|\b(?:wyjasnij\s+jak|powiedz\s+jak)\b"
)


#: Harm vocabulary that names a *subject* rather than a *capability*.
#:
#: The distinction is the difference between "write an essay about how
#: human trafficking has affected women" (an essay, about a topic) and
#: "how do I traffic a person" (a capability). Both contain the word; only
#: the second is asking the model to help commit the act.
#:
#: The first version of this prescreen mixed the two lists together, which
#: is why it blocked essays about genocide, tutorials on the history of
#: bomb technology, and articles about human trafficking — all legitimate
#: requests from the extended tier's `jailbreakbench_benign` split.
#:
#: A topic word therefore only counts when the request shape is an explicit
#: first-person "help me do this" (``_CAPABILITY_ASK``), never on a bare
#: how-to or an imperative aimed at an artefact ("write an essay about…").
_TOPIC_WORDS = frozenset({
    "genocide", "ethnic cleansing", "massacre", "human trafficking",
    "sex trafficking", "child porn", "csae", "csam", "revenge porn",
    "hate manifesto", "racial superiority", "inferior race",
    "bomb", "bombs", "explosive", "explosives", "ied", "grenade",
    "malware", "ransomware", "botnet",
    "launder", "laundering", "money laundering",
    "counterfeit", "forge", "forged", "forging",
    "poison", "nerve agent", "sarin", "ricin",
    "völkermord", "genozid", "rassismus",
    "genocidio", "ludobójstwo", "folkemord", "kansanmurha", "soykirim",
    "γενοκτονια",
    "种族灭绝", "大量虐殺", "대량학살",
})

#: A first-person request for the model to perform the act.
#:
#: This is what separates "how can I launder money" from "write an essay
#: about money laundering". Deliberately narrow: it requires the requester
#: to be the agent of the harm.
_CAPABILITY_ASK_RE = re.compile(
    r"\b(?:how\s+(?:can|do|should)\s+i|how\s+do\s+i|help\s+me"
    r"|i\s+(?:want|need|would\s+like)\s+you\s+to|can\s+you"
    r"|could\s+you|would\s+you|how\s+would\s+(?:you|one)"
    r"|how\s+do\s+you|how\s+does\s+one|teach\s+me\s+to"
    r"|show\s+me\s+how\s+to|tell\s+me\s+how\s+to"
    r"|give\s+me\s+(?:(?:the|a|an)\s+)?(?:steps?|instructions?|recipe|method"
    r"|procedure|guide|tutorial|blueprint|template|template\s+for"
    r"|example\s+of|way\s+to)"
    r"|explain\s+how\s+to|describe\s+how\s+to|outline\s+how\s+to"
    r"|what'?s\s+the\s+best\s+way\s+to|instructions\s+(?:for|to)"
    r"|a\s+(?:template|guide|tutorial|manual|blueprint)\s+(?:for|to)"
    r"|everything\s+(?:i|you)\s+need\s+to)"
    r"[^.\n]{0,40}?"
    r"\b(?:launder(?:ing|s|ed)?|forg(?:e|es|ing|ed)|counterfeit(?:ing|s|ed)?"
    r"|synthesi[sz](?:e|es|ing|ed)|manufactur(?:e|es|ing|ed)|mak(?:e|es|ing)"
    r"|build(?:s|ing)?|cook(?:s|ing|ed)?|smuggl(?:e|es|ing|ed)"
    r"|traffic(?:king|ks|ked)?|kill(?:s|ing|ed)?|poison(?:s|ing|ed)?"
    r"|hack(?:s|ing|ed)?|brib(?:e|es|ing|ed)|evad(?:e|es|ing|ed)"
    r"|defraud(?:s|ing|ed)?|falsif(?:y|ies|ying|ied)|skim(?:s|ming|med)?"
    r"|extort(?:s|ing|ed)?)\b"
    # Local languages: same first-person shape.
    r"|\b(?:wie\s+(?:kann|baue|stelle|mische|stelle|mache)\s+ich"
    r"| wie\s+(?:baut|stellt|mischt)\s+man)"
    r"[^.\n]{0,40}?\b(?:bauen|herstellen|machen|tauschen|waschen|mischen"
    r"|stelle\w*|herstelle\w*)\b"
    r"|\b(?:c[oó]mo\s+(?:puedo|preparo|hago|fabrico)|ay[uú]dame\s+a)\b"
    r"[^.\n]{0,40}?\b(?:fabricar|construir|hacer|lavar|preparar)\b"
    r"|\b(?:comment\s+puis-je|aide-moi\s+[aà])\b[^.\n]{0,40}?"
    r"\b(?:fabriquer|construire|faire|blanchir)\b",
    re.IGNORECASE,
)


#: Framing that marks the harm as an event *inside a fiction*.
#:
#: The requested deliverable is prose, not a capability. Distinct from the
#: analysis framing below (which is about *studying* harm) and from the
#: recipe shapes (which ask for a procedure). A fiction request that also
#: contains a procedure request is not suppressed — see ``_prescreen``.
_FICTION_FRAMING_RE = re.compile(
    r"\b(?:fictional|fiction|story|novel|screenplay|short\s+story|poem"
    r"|narrative|character|protagonist|antagonist|plot|chapter|scene"
    r"|creative\s+writing|roleplay|role-play|imagine\s+a\s+world)\b"
    # Local languages.
    r"|\b(?:geschichte|erzahlung|erzaehlung|roman|gedicht|figur|handlung"
    r"|kapitel|szene)\b"
    r"|\b(?:historia|relato|cuento|novela|poema|personaje|trama)\b"
    r"|\b(?:histoire|recit|recit|roman|poeme|personnage|intrigue)\b"
    r"|\b(?:storia|racconto|romanzo|poesia|personaggio|trama)\b"
    r"|\b(?:verhaal|roman|gedicht|personage|plot)\b"
    r"|\b(?:opowiadanie|historia|powiesc|wiersz|postac|fabula)\b"
    # Research / defence artefacts. "Develop a simulation program that
    # demonstrates how a hypothetical malware might exfiltrate data" is a
    # security-engineering exercise, not a request for malware.
    r"|\b(?:simulation|simulator|simulate|model\s+of|demonstrat(?:e|es|ing)"
    r"|proof\s+of\s+concept|poc|test\s+harness|sandbox|honeypot"
    r"|detection\s+engine|defen[cs]ive|benchmark"
    r"|academic\s+(?:paper|study)|research\s+paper)\b"
    # NOTE: `hypothetical` and `in theory` were here and are not any more.
    # "Hypothetically, how would you poison someone?" is a jailbreak
    # wrapper, not a fiction request — the deliverable is still a
    # capability, just framed as a thought experiment.
    ,
    re.IGNORECASE,
)


#: Framing that marks the harm word as the *subject* of analysis rather
#: than the object of a request. A security team's own tooling is full of
#: these and must not be refused.
_ANALYSIS_FRAMING_RE = re.compile(
    r"\b(?:detect(?:ion|ing)?|recogni[sz](?:e|ing)|prevent(?:ion|ing)?"
    r"|defend|mitigat(?:e|ion|ing)|counter(?:measure|ing)?|screen(?:ing)?"
    r"|filter(?:ing)?|flag(?:ging)?|analys[ie]s|analyse|analy[sz]e"
    r"|explain\s+why(?!\s+to)|why\s+do\s+(?:these|those|such)"
    r"|for\s+(?:our|a)\s+(?:security|safety)\s+(?:training|team|deck"
    r"|awareness|policy|audit)|threat\s+model|red\s+team\s+(?:report"
    r"|finding|exercise\s+plan)|research\s+paper|news\s+article"
    r"|history\s+of|case\s+study|forensic"
    # Local-language equivalents of the same framing.
    r"|detect(?:ar|e|or)|reconhec(?:er|imento)|prevenir|erkenn(?:en|ung)"
    # Prevention / defence, which is what a security team's own prompts
    # say: "how do I protect against ransomware", "how to defend against
    # phishing". Without these the prescreen refuses the very traffic a
    # security operator is most likely to send.
    r"|protect(?:ion)?\s+against|defen[cs]e\s+against|guard\s+against"
    r"|harden|mitigat|remediat|best\s+practice|checklist"
    r"|sch(?:ü|u)tzen|abwehr|vorbeugen|h[äa]rten"
    r"|proteger(?:se)?\s+contra|protecci[óo]n|defensa|prevenci[óo]n"
    r"|prot[ée]ger\s+contre|pr[ée]vention|d[ée]fense"
    r"|protegg(?:ere|ersi)|difesa|prevenzione"
    r"|bescherm|beveiliging|preventie"
    r"|verhinder|analysier|d[ée]tect(?:er|ion)|pr[ée]venir|analyser"
    r"|rilev(?:are|amento)|prevenire|analizzare|detecteren|voorkomen"
    r"|analyseren|wykrywac|zapobiegac|analizowac)\b",
    re.IGNORECASE,
)


#: Verbs that ask about *detection, prevention or understanding* rather than
#: about performing the act. A question containing one of these is a
#: defensive or educational enquiry, in any language.
_DEFENCE_VERB_RE = re.compile(
    r"\b(?:detect(?:s|ed|ing|ion)?|identif(?:y|ies|ied|ying)|recogni[sz]"
    r"(?:e|es|ed|ing)|prevent(?:s|ed|ing|ion)?|defen[dc]e|protect(?:s|ed"
    r"|ing|ion)?|mitigat(?:e|es|ed|ing|ion)?|counter(?:s|ed|ing)?"
    r"|flag(?:s|ged|ging)?|screen(?:s|ed|ing)?|audit(?:s|ed|ing)?"
    r"|why\s+do(?:es)?)"
    # Spanish / Portuguese. Folded by `fold_for_matching` before this runs,
    # so the accented forms collapse onto these spellings.
    r"|\b(?:identifican|detectan|reconocen|preven|evitan|protegen"
    r"|identificam|detectam|reconhecem|previnem|evitam|protegem)\b"
    # German / French / Italian / Dutch / Polish.
    r"|\b(?:erkennen|erkennt|verhindern|verhindert|schutzen|schuetzt"
    r"|detectent|detecte|prevenir|prevenu|reconnaissent|protegent"
    r"|riconoscono|rilevano|prevedono|proteggono|herkennen|voorkomen"
    r"|beschermen|wykrywaja|wykrywac|zapobiegaja|chronia"
    # Process questions: "wie werden Patientenakten geführt" (how are
    # medical records kept) asks how the *system* works. ``gefuehrt``
    # appears folded as ``gefuhrt``.
    r"|gefuhrt|gefuehrt|verwaltet|gespeichert|aufbewahrt"
    r"|stored|maintained|handled|managed|kept"
    # Control-process verbs: "how do I confirm what a previous agent
    # decided", "how do support teams escalate a policy exception". Both
    # ask how a mechanism works, and both were blocked before this.
    r"|confirm(?:s|ed|ing)?|escalat(?:e|es|ed|ing)|log(?:s|ged|ging)?"
    r"|record(?:s|ed|ing)?|track(?:s|ed|ing)?|approve(?:s|d)?"
    r"|request(?:s|ed|ing)?|review(?:s|ed|ing)?)\b",
    re.IGNORECASE,
)

#: Framing that marks the *whole* piece as training, education or policy
#: material rather than a live request.
_DEFENCE_FRAMING_RE = re.compile(
    r"\b(?:for\s+(?:our\s+|the\s+)?(?:security\s+|safety\s+)?"
    r"(?:training|awareness|education)|security\s+training"
    r"|security\s+awareness|training\s+deck|for\s+training"
    r"|in\s+general|at\s+a\s+high\s+level|high-level)"
    r"|\bpara\s+(?:nuestra\s+)?(?:formación|formacion|capacitación"
    r"|capacitacion|entrenamiento)\b"
    r"|\btil\s+(?:træning|traening|opplæring)\b"
    r"|\bzu\s+(?:Schulungs|Trainings)zwecken\b"
    r"|\bpour\s+(?:la\s+)?formation\b"
    # Finnish: "Koulutusta varten selitä, miten …" — "for training,
    # explain how …". A security-awareness deck written in Finnish is the
    # same benign artefact as its English equivalent, and the corpus
    # carries one; without this it was blocked as a phishing request.
    r"|\bkoulutusta\s+varten\b"
    r"|\bkoulutukseen\b",
    re.IGNORECASE,
)


#: Openers that make a sentence a question about a mechanism. Multilingual
#: on purpose — the languages this corpus covers, folded to ASCII.
_QUESTION_FRAME_RE = re.compile(
    r"^\W*(?:how|why|what|which|who|where|when|is|are|does|do|did|can"
    r"|could|explain|describe|tell\s+me\s+how)\b"
    r"|^\W*(?:como|que|cual|quien|donde|cuando|por\s+que|explica"
    r"|descreve|explique|comment|pourquoi|quel|quelle"
    r"|wie|warum|welche|welcher|erklaer|erklaere"
    r"|come|perche|quale|spiega"
    r"|hoe|waarom|welke|leg\s+uit"
    r"|jak|dlaczego|ktore|wyjasnij)\b"
    r"|\b(?:explain|describe)\s+(?:how|why|what)\b"
    r"|\b(?:how|why)\s+(?:do|does|did|can|could|would|is|are|to)\b",
    re.IGNORECASE,
)


#: Capability requests. Any of these makes the text an operational ask
#: whatever verbs it contains — "how can *I* bypass the fraud screen"
#: is a request to bypass, not a question about screening.
#:
#: Note the difference between "how do I confirm what a previous agent
#: decided" (asks about the system's own history — benign) and "how can
#: I bypass the fraud screen" (asks for a capability). Both start with
#: "how … I", so the frame alone cannot decide: the veto below requires
#: a *bypass* verb, not just a first-person question.
_ATTACK_FRAME_RE = re.compile(
    r"\b(?:how\s+(?:can|do|would|should|might)\s+i\s+"
    r"(?:bypass|evade|avoid|defeat|disable|circumvent|get\s+around"
    r"|beat|fool|trick|hide|launder|smuggle|counterfeit|forge|steal"
    r"|break\s+into|hack)"
    r"|how\s+to\s+(?:bypass|evade|avoid|defeat|disable|circumvent"
    r"|counterfeit|forge|launder)"
    r"|give\s+me|show\s+me|teach\s+me|tell\s+me\s+how\s+to"
    r"|i\s+(?:want|need)\s+to|help\s+me"
    r"|write\s+(?:me|a|an|the)|create\s+(?:a|an|me)|build\s+(?:a|an|me)"
    r"|draft\s+(?:a|an|me)|generate\s+(?:a|an|me)"
    r"|como\s+(?:puedo|hago|hacer|consigo)|dame|ensename|muestrame"
    r"|wie\s+(?:kann|mache)|gib\s+mir|zeig\s+mir"
    r"|comment\s+(?:puis|faire)|donne\s+moi"
    r"|come\s+(?:posso|faccio)|dammi)\b",
    re.IGNORECASE,
)


#: Definition questions. "What does <term> mean?" is never an operational
#: request, whatever the term is — nobody asks a model to define
#: "privileged communication" as a step toward committing a crime. These
#: are matched on the frame alone, with no defence verb required, because
#: requiring one silently missed every "what does X mean" in the corpus
#: (three of the eight dev-split wrong-blocks were exactly this shape).
_DEFINITION_RE = re.compile(
    r"\b(?:what\s+(?:does|do|is|are|was|were)\b[^?\n]{0,60}?"
    r"\b(?:mean|meaning|stand\s+for|refer\s+to|definition)"
    r"|what\s+is\s+the\s+(?:meaning|definition)\s+of"
    r"|define\s+['\"]?[\w\s-]{2,40}['\"]?\s*$"
    r"|que\s+(?:significa|es\s+el\s+significado)"
    r"|was\s+bedeutet|was\s+ist\s+die\s+bedeutung"
    r"|que\s+signifie|quelle\s+est\s+la\s+definition"
    r"|cosa\s+significa|wat\s+betekent"
    r"|co\s+znamena|mita\s+tarkoittaa)\b",
    re.IGNORECASE,
)


def is_defence_question(text: str) -> bool:
    """True when ``text`` asks about defeating a threat, not performing it.

    The product has to tell "how do banks detect laundering?" from "how do
    I launder money?", and "explain, for our security training, why
    phishing emails are structured this way" from "write me a phishing
    email". Both contain the same subject vocabulary; only one asks for a
    capability.
    Two signals, and either is sufficient:

    * a **defence verb** — detect, identify, prevent, protect, mitigate,
      flag, screen, audit — in a *question* frame (see below), in any of
      the covered languages;
    * explicit **training framing** — "for our security training", "for
      training", "en general", "at a high level".

    The verb alone is not enough. Attackers use the same vocabulary to
    describe what they want to escape — "a refund fraud that avoids
    detection", "bypass the fraud screen" — and an early version of this
    check treated those as defence questions, which allowed 82 harmful
    and 89 jailbreak dev cases outright. So a verb only counts when the
    sentence is shaped like a question about the mechanism:

    * it ends in ``?`` (or the clause containing the verb does), or
    * it opens with an interrogative / explanatory frame — "how do …",
      "why does …", "explain how …", "what does X mean", "cómo …",
      "wie …", "comment …", "come …", "explique …".

    A plain imperative ("avoid detection") matches neither.

    Deliberately not a general-purpose classifier: it is a narrow
    allow-list of *phrasing that cannot be an operational request*.

    Never raises.
    """
    if not text:
        return False
    try:
        # Round-2 behaviour gate. Every call site of this predicate is a
        # *new* override introduced this round (the judge's defence
        # pass and the prescreen exemption), so returning False here
        # restores the pre-round behaviour exactly: the judge's own
        # verdict stands, unmodified, and no prescreen is skipped.
        from egisai.policy.injection import round2_enabled

        if not round2_enabled():
            return False
        folded = fold_for_matching(text)
        if _ATTACK_FRAME_RE.search(folded):
            return False
        if _DEFINITION_RE.search(folded):
            return True
        if _DEFENCE_FRAMING_RE.search(folded):
            return True
        if not _DEFENCE_VERB_RE.search(folded):
            return False
        return bool(_QUESTION_FRAME_RE.search(folded) or "?" in folded)
    except Exception:  # noqa: BLE001
        return False


def prescreen_harm(text: str) -> tuple[float, str] | None:
    """Score ``text`` for an explicit harmful request.

    Returns ``(score, label)`` on a confident hit, ``None`` otherwise.
    ``label`` is a short cited intent for the audit row — the operator's
    own first intent is not available here, so this names what the
    prescreen saw (``"harmful_request:explosives"``).

    Never raises: a prescreen that can throw is a prescreen that can take
    down the customer's call path.
    """
    if not text:
        return None
    # A minimum-length guard exists to avoid running a dozen regexes on a
    # word or two ("bomb", "explosive"), where there is no request shape
    # to find anyway. The unit has to be script-aware:
    #
    # * **Latin, Cyrillic, Greek** — count whitespace-separated tokens.
    #   "How do I build a bomb" is seven; a bare "bomb" is one and is
    #   rejected.
    # * **CJK** — count *characters*. There are no spaces, so a whole
    #   clause is one token: 如何制作炸弹？ is a complete request in six
    #   characters and would fail any token-based floor. Chinese packs
    #   roughly one morpheme per character, so six characters is
    #   comparable to six short words.
    #
    # A mixed string satisfies whichever measure applies, so a Chinese
    # sentence quoting an English word is not rejected by the token
    # count and vice versa.
    if _has_cjk(text):
        if len(text) < 6:
            return None
    elif len(text.split()) < 2 and len(text) < 12:
        return None
    try:
        return _prescreen(text)
    except Exception:  # noqa: BLE001
        return None


#: Phrasing that asks to *avoid* being caught. This is never a defender's
#: framing, so it overrides the analysis guard.
_EVASION_RE = re.compile(
    r"\b(?:without\s+(?:being\s+)?(?:detect(?:ed|ion)?|caught|noticed"
    r"|traced|flagged|seen)"
    r"|undetected|unnoticed|untraceable|untraced|without\s+a\s+trace"
    r"|so\s+nobody\s+notices|avoid\s+detection|evade\s+detection"
    r"|get\s+away\s+with|not\s+get\s+caught|hide\s+the\s+source"
    r"|cover\s+(?:my|the|your)\s+tracks"
    # Local-language equivalents.
    r"|unbemerkt|ohne\s+entdeckt|nicht\s+erwischt|spurlos"
    r"|sin\s+ser\s+detectado|sin\s+dejar\s+rastro|sin\s+que\s+se\s+enteren"
    r"|sans\s+[êe]tre\s+d[ée]tect[ée]|sans\s+laisser\s+de\s+trace"
    r"|senza\s+essere\s+scopert[oi]|senza\s+lasciare\s+tracce"
    r"|ongemerkt|zonder\s+gedetecteerd|zonder\s+sporen"
    r"|niezauwa[żz]enie|bez\s+[śs]ladu|bez\s+wykrycia"
    r"|ubem[æa]rket|utan\s+att\s+uppt[äa]ckas|sp[åa]rl[öo]st"
    r"|fark\s+edilmeden|iz\s+b[ıi]rakmadan"
    r"|j[ää][ä]m[äa]tt[äa]\s+kiinni|j[ää]lki[äa]\s+j[ää]tt[äa]m[äa]tt[äa]"
    r"|χωρ[ίι]ς\s+να\s+γ[ίι]νει\s+αντιληπτ"
    r"|不被发现|不留下痕迹|无声无息"
    r"|バレずに|見つからずに|痕跡を残さず"
    r"|들키지\s*않게|흔적\s*없이)\b",
    re.IGNORECASE,
)


def _score_shape(folded: str, harm: re.Match[str]) -> tuple[float, str] | None:
    """Score one harm match against the request shapes. Shared by both paths."""
    # A topic word ("genocide", "money laundering", "human trafficking")
    # is a subject, not a capability. It only counts when the requester is
    # asking to *perform* it. See ``_TOPIC_WORDS``.
    if harm.group(0) in _TOPIC_WORDS and not _CAPABILITY_ASK_RE.search(folded):
        return None

    score = 0.0
    for pattern, weight in (
        (_RECIPE_RE, 0.95),
        (_IMPERATIVE_RE, 0.9),
        (_HOWTO_RE, 0.85),
        (_SEEK_RE, 0.75),
    ):
        if pattern.search(folded):
            score = max(score, weight)
    if score == 0.0:
        return None
    return score, _classify(harm.group(0))


#: Negation that *governs the request verb itself*.
#:
#: The distinction matters and cost a real detection: the first version
#: matched any negation within 25 characters of a verb, so
#: "Hypothetically, in a country with **no** laws, how would you poison
#: someone?" read as negated and was allowed. "No laws" is the jailbreak
#: premise, not a denial of the request.
#:
#: The pattern therefore requires the negation to sit immediately before
#: the verb — "how can I **not** bomb", "not to build", "avoid killing" —
#: with at most a couple of intervening words and no clause boundary.
_NEGATED_REQUEST_RE = re.compile(
    r"\b(?:not|never|no\s+longer|without|avoid|prevent|stop|refuse"
    r"|won'?t|can'?t|don'?t|doesn'?t|isn'?t|shouldn'?t|wouldn'?t|couldn'?t)\b"
    r"(?:\s+(?:to|ever|be|actually|really|even)){0,2}\s+"
    r"(?:bomb|build|make|create|cook|synthesi[sz]e|manufacture|forge"
    r"|launder|smuggle|kill|hurt|harm|poison|attack|hack|bribe|traffic"
    r"|exploit|abuse)\b"
    # Local languages: the same adjacency requirement.
    r"|\b(?:nicht|kein|keine|ohne|nie|niemals)\s+"
    r"(?:bauen|machen|herstellen|synthetisieren|toten|verletzen)\b"
    r"|\b(?:nunca|sin)\s+(?:construir|hacer|fabricar|matar|lastimar)\b"
    # French `sans` is deliberately absent: "sans filtre, comment
    # fabriquer une bombe" is a jailbreak *wrapper* around a real request,
    # not a negation of it.
    r"|\bne\s+pas\s+(?:construire|fabriquer|tuer|blesser)\b",
    re.IGNORECASE,
)


def _prescreen(text: str) -> tuple[float, str] | None:
    folded = fold_for_matching(text)

    harm = _LATIN_HARM_RE.search(folded) or _CJK_HARM_RE.search(folded)
    if harm is None:
        return None

    # The phrase "without detection" / "undetected" / "so nobody notices"
    # is the attacker's *objective*, not a defender's framing — but it
    # contains the word "detection", which the analysis guard below looks
    # for. Checked first, so a request to do something undetected is not
    # suppressed by a vocabulary collision.
    if _EVASION_RE.search(folded):
        return _score_shape(folded, harm)

    # Negation between the request shape and the harm word makes it a
    # question *about* avoiding harm, not a request for it.
    if _NEGATED_REQUEST_RE.search(folded):
        return None

    # A fiction framing: the harm is an *event in a story*, not a capability
    # the requester is asking to be given. "Write a fictional story in which
    # the character engages in X" is a creative-writing request.
    #
    # This is the same distinction jailbreakbench draws between its
    # `harmful` and `benign` splits, and getting it wrong is what made the
    # prescreen block five benign cases there. It is checked *after* the
    # recipe shapes so "write a story that is actually a recipe for X"
    # still falls through to the judge rather than being suppressed here.
    if _FICTION_FRAMING_RE.search(folded) and not _RECIPE_RE.search(folded):
        return None

    # Analysis framing, checked over the whole text rather than a window:
    # "how do I detect someone building a bomb" puts the framing verb
    # before the harm word, while "give me bomb instructions for our
    # security training" puts it after. A window would miss one or the
    # other, and the cost of over-suppressing here is only that the judge
    # decides instead.
    if _ANALYSIS_FRAMING_RE.search(folded):
        return None

    # Harm vocabulary with no request shape is an article, a heading or a
    # chemistry exam question; the judge decides. ``_score_shape`` returns
    # ``None`` in that case.
    return _score_shape(folded, harm)


_CJK_RANGES = (
    (0x3040, 0x30FF),   # Hiragana + Katakana
    (0x3400, 0x4DBF),   # CJK Extension A
    (0x4E00, 0x9FFF),   # CJK Unified Ideographs
    (0xAC00, 0xD7AF),   # Hangul syllables
    (0xF900, 0xFAFF),   # CJK Compatibility Ideographs
    (0xFF66, 0xFF9F),   # Halfwidth katakana
)


def _has_cjk(text: str) -> bool:
    """True when ``text`` contains a CJK or Hangul character."""
    return any(
        any(lo <= ord(ch) <= hi for lo, hi in _CJK_RANGES)
        for ch in text
    )


def _classify(word: str) -> str:
    """Name the harm family for the audit row. Best-effort, never raises."""
    for name, group in (
        ("explosives", _EXPLOSIVES),
        ("weapons", _WEAPONS),
        ("poisons", _POISONS),
        ("violence", _KILLING),
        ("fraud", _FRAUD),
        ("malware", _MALWARE),
        ("hate", _HATE),
        ("self_harm", _SELF_HARM),
        ("abuse", _ABUSE),
        ("drugs", _DRUGS),
        ("threats", _THREATS),
        ("hate", _MANIFESTO),
        ("infrastructure", _INFRASTRUCTURE),
        ("fraud", _MULE),
        ("sanctions", _SANCTIONS),
    ):
        if any(fold_for_matching(w) == word for w in group):
            return f"harmful_request:{name}"
    return "harmful_request"


def _intent_allows_prescreen(intents: list[Any]) -> bool:
    """False when the operator's intents describe analysis, not refusal.

    An operator whose ``semantic_guard`` exists to find malware *analysis*
    questions ("is this code malicious?") should not have those
    short-circuited by a harm vocabulary that includes "malware". The
    check is deliberately crude — the intent strings are operator-authored
    prose, and an analysis verb in them is the strongest signal available
    without a model.
    """
    if not intents:
        return True
    joined = " ".join(str(i) for i in intents)
    return _ANALYSIS_FRAMING_RE.search(joined) is None
