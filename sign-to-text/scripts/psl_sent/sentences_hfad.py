r"""Sentence writer that uses ONLY the HFAD signs (stage A: the 775 single-sign HFAD entries).

    .venv\Scripts\python -I scripts\psl_sent\sentences_hfad.py --n 60000 --seed 0

Every token is an HFAD gloss exactly as in data/manifests/hfad_index.csv (`i(me)`, `tm`, `jaein`, `gy`, `ka` ...).
The sentences are "signed Urdu": Urdu word order (time, subject, object, verb last, question word just before
the verb, `not` just before the verb) and Urdu agreement of the inflected HFAD forms:

    person / number / gender of the SUBJECT  ->  am / is / are,  tha / thi / thy,  ga / gi / gy,
                                                 krta / krti / krty,  rha / rhi / rhy / rhin,  chuka / chuki / chuky,
                                                 jaun / jao / jaein / jaey,  aaun / aao / aaein / aaey,
                                                 gia / gei / gey,  aaia / aaei / aaey,  krun / kro / krein / kry
    gender / number of the POSSESSED noun   ->  mera / meri / mery,  tmhara ..., hmara ..., apna ..., ka / ki / ky
                                                 (the "mery / ky" form also before a noun followed by in, to, from ...)
    gender / number of the OBJECT           ->  dikha / dekhi / dekhy after `ny` (Urdu past of "see")

Where this comes from: general Urdu grammar as the writer (a language model, not a native signer) knows it, the
HFAD gloss list, and the English / Urdu word lists of each gloss in pk-dictionary-mapping.json. The real HFAD
sentences (pk-sentence-mapping.json) are used ONLY as a ban list. Urdu noun genders in WORDS below were assigned
by the writer and are NOT checked by a native speaker. Nothing here is a claim about how Deaf people sign PSL.

Output: data/sentences/psl_sentences_hfad_v0.jsonl (+ _stats.json). Fields: id, lemmas (the HFAD glosses), english,
template, kind (statement / question / command / negative), length, style ("hfad_signed_urdu").
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sent_common as sc  # noqa: E402
from sent_common import Skip, a_an, cap, plural, v3, vpast, ving  # noqa: E402

ROOT = sc.ROOT

# ------------------------------------------------------------------------------------------------ the words
# class -> "gloss:english:gender[*weight]" items; gender m / f (Urdu), a trailing "p" = plural noun,
# "M" = no article in English (mass or proper). ASSUMPTION: genders follow the usual Urdu word of each gloss.
WORDS = {
    "KIN": """mother:mother:f*8; papa:father:m*8; brother:brother:m*6; sister:sister:f*6; friend:friend:m*6;
        son:son:m*2; daughter:daughter:f*2; husband:husband:m; wife:wife:f; teacher:teacher:m*4;
        chcha:uncle:m; chchi:aunt:f; khalh:aunt:f; khalu:uncle:m; mamon:uncle:m; mmani:aunt:f; phupha:uncle:m;
        phuphi:aunt:f; maternal-grandfather:grandfather:m; maternal-grandmother:grandmother:f;
        paternal-grandfather:grandfather:m*2; paternal-grandmother:grandmother:f*2; brothers-daughter:niece:f;
        brothers-son:nephew:m; brothers-wife:sister-in-law:f; sisters-daughter:niece:f; sisters-son:nephew:m;
        neighbors:neighbour:m; relative(family):relative:m; doctor(physician):doctor:m; principal:principal:m;
        owner:boss:m; servant:servant:m""",
    "PERSON": """boy:boy:m*6; girl:girl:f*6; male:man:m*3; woman:woman:f*3; old-man:old man:m; old-woman:old woman:f;
        teacher:teacher:m*6; student:student:m*5; doctor(physician):doctor:m*4; principal:principal:m*2;
        farmer:farmer:m*3; police-officer:policeman:m*2; servant:servant:m; laborer:labourer:m*2; lawyer:lawyer:m;
        solider:soldier:m*2; security-guard:guard:m*2; monitor(prefect):class monitor:m*2; patient(sick):patient:m*2;
        owner:shop owner:m""",
    "ODD_PERSON": """thief:thief:m*3; dacoit:robber:m*2; spy:spy:m; gangster:gangster:m; enemy:enemy:m; beggar:beggar:m*2;
        chairman:chairman:m; prime-minister:prime minister:m*2; cheif:chief:m; founder:founder:m; judge(noun):judge:m*2;
        poet:poet:m*2; imam:imam:m; nawab:nawab:m; chaudhary:chaudhary:m; christian:Christian:m; hindu:Hindu:m;
        infidel:unbeliever:m; fool:fool:m; miser:miser:m""",
    "MATERIAL": "gold:gold:mM*3; silver:silver:fM*3; coal:coal:mM*2; clay:clay:fM*2; iron(metal):iron:mM*2; china-clay:china clay:fM; limestone:limestone:mM",
    "PROF": """student:student:m*6; teacher:teacher:m*6; doctor(physician):doctor:m*6; farmer:farmer:m*3;
        lawyer:lawyer:m*2; judge(noun):judge:m*2; poet:poet:m*2; police-officer:policeman:m*3;
        laborer:labourer:m*2; servant:servant:m; solider:soldier:m*3; security-guard:guard:m*2;
        principal:principal:m*2; monitor(prefect):class monitor:m*2; patient(sick):patient:m; muslim:Muslim:m*2""",
    "PLACE": """school:school:m*10; house:home:mM*8; market:market:m*6; hospital:hospital:m*4; mosque:mosque:f*4;
        office:office:m*4; college:college:m*3; university:university:f*3; library:library:f*4; shop:shop:f*3;
        bank(institution):bank:m*3; garden:garden:m*3; ground(land):field:m*4; classroom:classroom:m*4;
        hotel:hotel:m*2; restaurant:restaurant:m*2; hostel:hostel:m*2; factory:factory:f*2; museum:museum:m*2;
        zoo:zoo:m*3; stadium:stadium:m*2; airport:airport:m*2; bus-stop:bus stop:m*2;
        railway-station:railway station:m*2; post-office:post office:m; bookshop:bookshop:f; village:village:m*3;
        city:city:m*2; staffroom:staffroom:m; school-canteen:school canteen:f*2; washroom:washroom:m*2;
        graveyard:graveyard:m; tomb:shrine:m; castle:fort:m; river:river:m*2; sea:sea:m*2; canal:canal:f;
        mountain:mountains:mp; jungle:forest:m*2; exhibition:exhibition:f; wedding:wedding:f*2;
        meeting(noun):meeting:f*2; feast:feast:f""",
    "CITY": """lahore:Lahore:mM*6; islamabad:Islamabad:mM*5;
        multan:Multan:mM*3; peshawar:Peshawar:mM*3; rawalpindi:Rawalpindi:mM*2;
        faisalabad:Faisalabad:mM*2; gujranwala:Gujranwala:mM; sialkot:Sialkot:mM; sargodha:Sargodha:mM;
        sheikhupura:Sheikhupura:mM; sahiwal:Sahiwal:mM; chakwal:Chakwal:mM; gujarat:Gujrat:mM; jhelum:Jhelum:mM;
        murree:Murree:mM*2""",
    "COUNTRY": """india:India:mM*2; china:China:mM*3; japan:Japan:mM*2;
        iran:Iran:mM; iraq:Iraq:mM; afghanistan:Afghanistan:mM; bangladesh:Bangladesh:mM; england:England:mM*2;
        america(country):America:mM*3; australia:Australia:mM; dubai:Dubai:mM*2; kuwait:Kuwait:mM;
        saudi-arabia:Saudi Arabia:mM*3; turkey(country):Turkey:mM""",
    "PROVINCE": "punjab:Punjab:mM*3; sindh:Sindh:mM*3; balochistan:Balochistan:mM*2; khyber-pakhtunkhwa:Khyber Pakhtunkhwa:mM*2",
    "LANDMARK": """badshahi-mosque:the Badshahi Mosque:fM*3; faisal-mosque:the Faisal Mosque:fM*2;
        minar-e-pakistan:Minar-e-Pakistan:mM*3; chauburji:Chauburji:fM; anarkali:Anarkali:mM; alhamra:Alhamra:mM;
        liberty(place):Liberty Market:mM; kalma-chowk:Kalma Chowk:mM""",
    "SCHOOL_THING": """book:book:f*8; notebook:notebook:f*5; pen:pen:m*6; pencil:pencil:f*6; eraser:eraser:m*3;
        sharpener:sharpener:m*3; ballpoint:ballpoint pen:m; bag(noun):bag:m*5; chair:chair:f*3; desk:table:f*3;
        calculator:calculator:m*2; diary:diary:f; meter-rod:ruler:m*2; ink:ink:fM; stapler:stapler:m; bell:bell:f;
        calendar:calendar:m; newspaper:newspaper:m*2; timetable:timetable:m; uniform(costume):uniform:m*2;
        identity-card:identity card:m; photo:picture:f*3; application(request):application:f; story:story:f*2""",
    "THING": """bottle(noun):bottle:f*2; closet:cupboard:f*2; camera:camera:m*2; tv:TV:m*3; alarm(clock):alarm clock:m;
        gate(noun):door:m*3; medication:medicine:fM*3; flower:flower:m*3; tree:tree:m*2; kameez:kameez:f*2;
        shirt:shirt:f*3; trousers:trousers:fp; jeans-pants:jeans:fp; frock:frock:f*2; scarf:scarf:m*2;
        slippers:shoe:m*3; tools:tools:mp; plants:plants:mp""",
    "VEHICLE": """car:car:f*5; bus:bus:f*5; van:van:f*2; train(vehicle):train:f*3; rickshaw:rickshaw:m*3;
        motorcycle:motorcycle:f*3; airplane:plane:m*2; ship(boat):ship:m; tractor:tractor:m; ambulance:ambulance:f;
        donkey-cart:donkey cart:f; fighter-jet:fighter jet:m""",
    "FRUIT": """apple:apple:m*4; banana:banana:m*4; mango:mango:m*5; orange(fruit):orange:m*3; grape:grapes:mp*2;
        guava:guava:m*2; apricot:apricot:f; lemon:lemon:m; melon:melon:m; watermelon:watermelon:m*2;
        pineapple:pineapple:m; pomegranate:pomegranate:m; strawberry:strawberry:f; coconut:coconut:m; jamun:jamun:mM;
        sugarcane:sugarcane:mM""",
    "VEG": """carrot:carrot:f*3; cauliflower:cauliflower:fM*2; cucumber:cucumber:m*2; eggplant:eggplant:m;
        garlic:garlic:mM; ginger:ginger:fM; okra:okra:fM*2; onion:onion:m*3; potato:potato:m*4; radish:radish:f;
        spinach:spinach:fM*2; tomato:tomato:m*3; coriander:coriander:mM; green-chilli:green chilli:f;
        red-chilli:red chilli:f""",
    "FOOD": """bread:bread:fM*4; roti:roti:fM*5; naan:naan:mM*2; rice:rice:mM*5; egg:egg:m*4; butter:butter:mM*2;
        yogurt:yogurt:mM*2; soup:soup:mM*2; fish:fish:fM*3; chicken-meat:chicken:mM*2; cow-meat:beef:mM;
        goat-meat:mutton:mM; burger:burger:m*3; cake:cake:m*3; biscuit:biscuit:m*3; toffee:toffee:f*2;
        sweets:sweets:fp*3; samosa:samosa:m*3; kebab:kebab:m*2; chana-chaat:chana chaat:fM; dahi-bhally:dahi bhallay:mM;
        noodles:noodles:mp; chips(fries):chips:mp*2; icecream:ice cream:fM*3; lentil:lentils:fp*2;
        salt:salt:mM; sugar:sugar:fM; flour:flour:mM""",
    "DRINK": "milk:milk:mM*5; tea:tea:fM*6; coffee:coffee:fM*2; juice:juice:mM*4; beverage:sherbet:mM",
    "ANIMAL": """cat:cat:f*5; dog:dog:m*5; cow:cow:f*4; goat:goat:m*3; horse:horse:m*3; donkey:donkey:m*2; camel:camel:m*2;
        elephant:elephant:m*3; lion:lion:m*4; monkey:monkey:m*3; giraffe:giraffe:m; bunny:rabbit:m*2; rat:rat:m*2;
        frog:frog:m; tortoise:tortoise:m; crocodile:crocodile:m; duck:duck:f*2; crow:crow:m*2; owl:owl:m;
        parrot:parrot:m*3; peacock:peacock:m*2; pigeon:pigeon:m*2; sparrow:sparrow:f*2; chicken:hen:f*2; fish:fish:f*2""",
    "COLOR": "black:black:m*3; blue:blue:m*4; brown:brown:m; grey:grey:m; pink:pink:m*2; purple:purple:m; red:red:m*4; white:white:m*4; yellow:yellow:m*3; orange(color):orange:m",
    "SUBJECT": """accounting:maths:mM*5; english(language):English:fM*5; urdu:Urdu:fM*5; science:science:fM*4;
        islamiat:Islamiat:fM*2; pakistan-studies:Pakistan Studies:mM*2; art:art:mM*2""",
    "DAY": """friday:Friday:mM*3; saturday:Saturday:mM*2; sunday:Sunday:mM*4; thursday:Thursday:mM*2;
        """,
    "MONTH": """january:January:mM*2; february:February:mM; march(month):March:mM; april(month):April:mM; may(month):May:mM;
        june:June:mM*2; july:July:mM; august(month):August:mM*2; december:December:mM*2;
        """,
    "NUM": "4:four:m*5; 5:five:m*4; 6:six:m*3; 7:seven:m*2; 8:eight:m*2; 9:nine:m; 10:ten:m*3",
    "NUM_BIG": "10:ten:m*3; 100:one hundred:m*3; 500:five hundred:m*2; 1000:one thousand:m*2; 10000:ten thousand:m; 100000:one lakh:m; 10000000:one crore:m",
    "PRAYER": "fajr:Fajr:fM*2; zuhr:Zuhr:fM; asr:Asr:fM; maghrib:Maghrib:fM; isha:Isha:fM",
    "EVENT": """examination:exam:m*5; holiday:holiday:f*5; wedding:wedding:f*3; birthday:birthday:f*3;
        meeting(noun):meeting:f*3; exhibition:exhibition:f; celebration:celebration:m; procession:procession:m;
        election:election:m; feast:feast:f; competition:competition:m*2; program:programme:m*2; drama:play:m;
        break(pause):break:m*2; hajj:Hajj:mM; result:result:m*2; assembly(congregation):school assembly:f*2;
        salat:prayer:f*2""",
    "WATCH": """movie:film:f*4; drama:drama:m*3; cartoon:cartoon:m*3; tv:TV:mM*4; photo:picture:f*2; exhibition:exhibition:f;
        procession:procession:m; rainbow:rainbow:f*2; moon:moon:mM*2; stars:stars:mp*2; sea:sea:m; river:river:m;
        zoo:zoo:m; museum:museum:m; spectacle:show:m; sky:sky:mM; sun:sun:mM; volcano:volcano:m;
        mountain:mountains:mp; canal:canal:f; program:programme:m; competition:competition:m""",
    # adjectives that describe a person: gloss:english
    "ADJ_P": """happiness:happy*6; unhappy:sad*4; upset:worried*3; ill:ill*5; unwell:unwell*2; busy:busy*5; lazy:lazy*3;
        weak:weak*2; wise:wise*2; famous:famous*2; safe:safe; angry(displeased):angry*4; embarrassed:embarrassed;
        anxious:restless; calm:calm; unoccupied:free*3; fit:fit*2; responsible:responsible; decent:decent;
        cunning:clever*2; fool:foolish; miser:stingy; illiterate:illiterate; workshy:work-shy; thirst:thirsty*3;
        poverty:poor*2; wealth:rich*2; true:truthful*2; untruth:a liar; heart-broken:heartbroken; hard-work:hard-working*3;
        stubbornness:stubborn; selfishness:selfish; greed:greedy; arrogance:arrogant; cruelty:cruel; fashionable:fashionable;
        beautiful:beautiful*2; good:good*5; wrong:wrong*2; achievement:successful*2; free(at-liberty):free;
        fail:a failure*0; proud:proud*0; shame:shy; quick:fast; extravagant:wasteful; masculine:masculine*0""",
    # adjectives that describe a thing: gloss:english
    "ADJ_T": """good:good*6; new:new*6; beautiful:beautiful*4; spoiled:broken*4; necessary:important*2; fashionable:fashionable;
        famous:famous; interesting:interesting*2; unnecessary:useless; safe:safe; final:the last one*0; easy:easy*0;
        difficult:difficult*0; fearsome:scary; pleasant:pleasant; white:white; black:black; red:red; blue:blue;
        yellow:yellow""",
    "ADJ_PLACE": "beautiful:beautiful*5; famous:famous*4; near:near*4; far:far*5; new:new*2; good:good*3; deserted:deserted; safe:safe*2; shut:closed*4",
    "ADJ_SUBJ": "easy:easy*5; difficult:difficult*5; interesting:interesting*4; necessary:important*3; good:good*2",
    "GOOD_THING": """discipline:discipline; punctuality:punctuality; hard-work:hard work*2; respect:respect*2; obedience:obedience;
        faith:faith; freedom:freedom*2; law:the law; help:help; mercy:mercy; calm:peace; true:the truth*2;
        information:information; workout:exercise*2; principle:having principles; focus:attention; relax:rest*2;
        achievement:success*2; suggestion:advice; approval:permission; salat:prayer*2; zakat:zakat; fasting:fasting;
        safe:safety; reconcile:peace-making; promise:a promise; purpose:a purpose; habit:a good habit*0; system:a system;
        foundation:a foundation; guardianship:trust; happiness:happiness*2; friend:friendship*0; fate:fate*0""",
    "BAD_THING": """untruth:lying*3; fraud:fraud*2; bribery:bribery*2; cruelty:cruelty*2; greed:greed*2; arrogance:arrogance*2;
        selfishness:selfishness; backbiting:backbiting*2; hate:hatred*2; noise:noise*2; sin:sin; stubbornness:stubbornness;
        defamation:humiliation; rebellion:rebellion; inflation(economic):inflation; poverty:poverty; damage:damage;
        anger:anger*2; extravagant:wasting money; duplicate:cheating*2; rumor:a rumour; nonsense:nonsense;
        excuse(justification):an excuse; workshy:shirking work; snatch:snatching; spy:spying*0; enemy:enmity;
        penalty:a fine*0; trouble:trouble*0""",
}

# things a person waits for, uses, looks for ... ("class" names of WORDS or single glosses with english)
CITY_PROVINCE = {"lahore": "punjab", "multan": "punjab", "rawalpindi": "punjab", "faisalabad": "punjab",
                 "gujranwala": "punjab", "sialkot": "punjab", "sargodha": "punjab", "sheikhupura": "punjab",
                 "sahiwal": "punjab", "chakwal": "punjab", "gujarat": "punjab", "jhelum": "punjab",
                 "murree": "punjab", "peshawar": "khyber-pakhtunkhwa", "k(double-handed-letter)": "sindh",
                 "q(double-handed-letter)": "balochistan"}
LANDMARK_CITY = {"badshahi-mosque": "lahore", "minar-e-pakistan": "lahore", "chauburji": "lahore", "anarkali": "lahore",
                 "alhamra": "lahore", "liberty(place)": "lahore", "kalma-chowk": "lahore", "faisal-mosque": "islamabad"}


class W:
    """One word: gloss, English, Urdu gender, plural?, article-less in English?"""
    __slots__ = ("g", "en", "gen", "pl", "bare")

    def __init__(self, g: str, en: str, flags: str = "m") -> None:
        self.g, self.en = g, en
        self.gen = "f" if flags.startswith("f") else "m"
        self.pl = "p" in flags[1:]
        self.bare = "M" in flags or self.pl

    def a(self) -> str:
        return self.en if (self.bare or self.en.startswith(("the ", "a ", "an "))) else a_an(self.en)

    def the(self) -> str:
        if self.en.startswith(("the ", "a ", "an ")) or (self.bare and not self.pl and self.en[:1].isupper()):
            return self.en
        return "the " + self.en

    def pls(self) -> str:
        return self.en if self.bare else plural(self.en, _IRR)


_IRR = {"man": "men", "woman": "women", "old man": "old men", "old woman": "old women", "policeman": "policemen",
        "thief": "thieves", "sister-in-law": "sisters-in-law", "class monitor": "class monitors", "fish": "fish",
        "mango": "mangoes", "potato": "potatoes", "tomato": "tomatoes", "bus": "buses"}


def parse_words() -> dict[str, sc.Bag]:
    out = {}
    for cls, spec in WORDS.items():
        items, weights = [], []
        for part in spec.replace("\n", " ").split(";"):
            part = part.strip()
            if not part:
                continue
            w = 1.0
            if "*" in part:
                part, ws = part.rsplit("*", 1)
                w = float(ws)
            bits = [b.strip() for b in part.split(":")]
            if w <= 0:
                continue
            items.append(W(bits[0], bits[1], bits[2] if len(bits) > 2 else "m"))
            weights.append(w)
        out[cls] = sc.Bag(items, weights)
    return out


# ------------------------------------------------------------------------------------------------ Urdu agreement
POSS = {"i": ("mera", "meri", "mery"), "tm": ("tmhara", "tmhari", "tmhary"), "we": ("hmara", "hmari", "hmary"),
        "self": ("apna(zati)", "apni", "apny")}
KA = ("ka", "of(ki)", "of(ky)")


def form3(gen: str, pl: bool, oblique: bool = False) -> int:
    """0 = masculine singular direct, 1 = feminine, 2 = masculine plural or masculine before a postposition."""
    if gen == "f":
        return 1
    return 2 if (pl or oblique) else 0


class Subj:
    """A person (or thing) with what Urdu agreement needs. p: "1", "2t" (tum), "2a" (aap), "3"."""

    def __init__(self, direct, en, p="3", pl=False, gen="m", obl=None, en_obj=None, en_poss=None, owner=None,
                 pron=None) -> None:
        self.direct = list(direct)
        self.obl = list(obl) if obl is not None else list(direct)
        self.en, self.p, self.pl, self.gen = en, p, pl, gen
        self.en_obj = en_obj or en
        self.en_poss = en_poss or (en + "'s")
        self.owner = owner        # "i" / "tm" / "we" for pronouns that have their own possessive signs
        self.pron = pron          # gloss of the pronoun, None for nouns

    # ---- agreement
    @property
    def plural_like(self) -> bool:
        return self.pl or self.p in ("2t", "2a")

    def cop(self) -> str:
        if self.p == "1" and not self.pl:
            return "am"
        return "is" if (self.p == "3" and not self.pl) else "are"

    def _g3(self, m: str, f: str, p: str) -> str:
        if self.gen == "f":
            return f
        return p if self.plural_like else m

    def was(self) -> str:
        return self._g3("tha", "thi", "thy")

    def fut(self) -> str:
        return self._g3("ga(will)", "gi", "gy")

    def hab(self) -> str:
        return self._g3("does(krta)", "does(krti)", "krty(do)")

    def prog(self) -> str:
        if self.gen == "f":
            return "rhin(-ing-auxiliary-verb)" if (self.p == "3" and self.pl) else "rhi(-ing-auxiliary-verb)"
        return "rhy(-ing-auxiliary-verb)" if self.plural_like else "rha(-ing-auxiliary-verb)"

    def perf(self) -> str:
        return self._g3("has(chuka)", "has(chuki)", "chuky(have)")

    def went(self) -> str:
        return self._g3("gia", "gei", "gey")

    def came(self) -> str:
        return self._g3("aaia(came)", "aaei(came)", "aaey")

    def subj_form(self, verb: str) -> str:
        table = {"do": ("krun", "krein", "kro", "krein", "kry", "krein"),
                 "go": ("jaun", "jaein", "jao", "jaein", "jaey", "jaein"),
                 "come": ("aaun", "aaein", "aao", "aaein", "aaey", "aaein"),
                 "see": ("dekhun", "dekhein", "dekho", "dekhein", "dekhy", "dekhein")}[verb]
        if self.p == "1":
            return table[1] if self.pl else table[0]
        if self.p == "2t":
            return table[2]
        if self.p == "2a":
            return table[3]
        return table[5] if self.pl else table[4]

    # ---- cases
    def erg(self) -> list[str]:
        return self.obl + ["ny"]

    def dat(self) -> list[str]:
        if self.pron == "i(me)":
            return ["me"]
        if self.pron == "tm":
            return ["tmhein"]
        if self.pron == "we":
            return ["us(we)"]
        return self.obl + ["to"]

    def with_(self) -> list[str]:
        if self.owner:
            return [POSS[self.owner][2], "with"]
        return self.obl + ["of(ky)", "with"]

    def of(self, noun: W, oblique: bool = False) -> list[str]:
        """Possessive in front of `noun` (without the noun)."""
        k = form3(noun.gen, noun.pl, oblique)
        if self.owner:
            return [POSS[self.owner][k]]
        return self.obl + [KA[k]]

    # ---- English
    def be(self) -> str:
        return {"am": "am", "is": "is", "are": "are"}[self.cop()]

    def was_en(self) -> str:
        return "was" if self.cop() in ("am", "is") else "were"

    def pres(self, base: str) -> str:
        return v3(base) if self.cop() == "is" else base

    def do_en(self) -> str:
        return "does" if self.cop() == "is" else "do"

    def have_en(self) -> str:
        return "has" if self.cop() == "is" else "have"


def noun_subj(w: W, det: list[str] | None = None, det_obl: list[str] | None = None, en: str | None = None) -> Subj:
    det = det or []
    det_obl = det if det_obl is None else det_obl
    e = en or w.the()
    poss = "their" if w.pl else ("her" if w.gen == "f" else "his")
    s = Subj(det + [w.g], e, "3", w.pl, w.gen, obl=det_obl + [w.g], en_obj=e, en_poss=e + "'s")
    s.poss_pron = poss
    return s


PRON_POSS_EN = {"i(me)": "my", "we": "our", "tm": "your", "aap": "your"}


class H:
    """The HFAD writer: classes + templates. All choices go through self.g (a sent_common.Gen)."""

    def __init__(self, seed: int | str = 0) -> None:
        self.g = sc.Gen(seed)
        self.g.classes = parse_words()
        self.g.classes["LETTER"] = sc.Bag(letter_words(_index_glosses()))

    # ------------------------------------------------------------------ pieces
    def pron(self, kinds: str = "i we tm aap he she they") -> Subj:
        k = self.g.choice(kinds.split(), None if self.g.uniform else
                          [{"i": 6, "we": 4, "tm": 4, "aap": 3, "he": 3, "she": 3, "they": 2}[x] for x in kinds.split()])
        if k == "i":
            gen = self.g.choice(["m", "f"])
            return Subj(["i(me)"], "I", "1", False, gen, en_obj="me", en_poss="my", owner="i", pron="i(me)")
        if k == "we":
            return Subj(["we"], "we", "1", True, "m", en_obj="us", en_poss="our", owner="we", pron="we")
        if k == "tm":
            gen = self.g.choice(["m", "f"], [3, 1])
            return Subj(["tm"], "you", "2t", False, gen, en_obj="you", en_poss="your", owner="tm", pron="tm")
        if k == "aap":
            return Subj(["aap"], "you", "2a", False, "m", en_obj="you", en_poss="your", pron="aap")
        if k == "he":
            return Subj(["that"], "he", "3", False, "m", en_obj="him", en_poss="his", pron="that")
        if k == "she":
            return Subj(["that"], "she", "3", False, "f", en_obj="her", en_poss="her", pron="that")
        return Subj(["that"], "they", "3", True, "m", en_obj="them", en_poss="their", pron="that")

    def owner(self, kinds: str = "i tm we aap") -> Subj:
        return self.pron(kinds)

    def kin(self, owner: Subj | None = None, kinds: str = "i tm we aap") -> Subj:
        w = self.g.pick("KIN")
        o = owner or self.owner(kinds)
        if o.pron == "we" and w.g in ("husband", "wife"):
            raise Skip
        en = f"{o.en_poss} {w.en}"
        s = Subj(o.of(w) + [w.g], en, "3", False, w.gen, obl=o.of(w, True) + [w.g], en_obj=en, en_poss=en + "'s")
        s.noun = w
        return s

    def person(self) -> Subj:
        w = self.g.pick("PERSON")
        det = self.g.choice([[], ["that"], ["it"]], [6, 2, 1])
        en = {0: w.the(), 1: "that " + w.en, 2: "this " + w.en}[[[], ["that"], ["it"]].index(det)]
        s = noun_subj(w, det, en=en)
        s.noun = w
        return s

    def group(self) -> Subj:
        k = self.g.choice([("all", "girl", "all the girls", "f"), ("all", "boy", "all the boys", "m"), ("all", "student", "all the students", "m"),
                           ("all", "people", "all the people", "m"), ("few", "student", "some students", "m"), ("few", "girl", "some girls", "f"),
                           ("few", "boy", "some boys", "m"), ("few", "people", "some people", "m"), ("all", "teacher", "all the teachers", "m"),
                           ("all", "woman", "all the women", "f"), ("4", "girl", "four girls", "f"),
                           ("5", "boy", "five boys", "m"), ("4", "friend", "four friends", "m")])
        s = Subj([k[0], k[1]], k[2], "3", True, k[3], en_obj=k[2], en_poss=k[2] + "'")
        s.group = True
        return s

    def subject(self, pron: float = 0.5, kin: float = 0.3, kinds: str = "i we tm aap he she they", group: float = 0.06) -> Subj:
        r = self.g.choice(["pron", "kin", "person", "group"], [pron, kin, max(0.0, 1 - pron - kin), group])
        if r == "pron":
            return self.pron(kinds)
        if r == "kin":
            return self.kin()
        if r == "group":
            return self.group()
        return self.person()

    @staticmethod
    def noq(s: Subj) -> None:
        """Yes / no questions about oneself ("Am I thirsty?") are left out."""
        if s.pron == "i(me)":
            raise Skip

    def third(self) -> Subj:
        return self.subject(pron=0.3, kin=0.4, kinds="he she they")

    def place(self):
        """(glosses, english with preposition-less name, W)."""
        c = self.g.choice(["PLACE", "CITY", "COUNTRY", "LANDMARK"], [10, 3, 1.5, 1])
        w = self.g.pick(c)
        return w, c

    def to_place_en(self, w: W, c: str) -> str:
        if w.g == "house":
            return "home"
        return "to " + (w.en if c in ("CITY", "COUNTRY", "LANDMARK") else w.the())

    def in_place_en(self, w: W, c: str) -> str:
        if w.g == "house":
            return "at home"
        if c in ("CITY", "COUNTRY"):
            return "in " + w.en
        if c == "LANDMARK":
            return "at " + w.en
        prep = "at" if w.g in ("school", "college", "university", "airport", "bus-stop", "railway-station",
                                "wedding", "meeting(noun)", "feast", "exhibition", "office", "market") else "in"
        return f"{prep} {w.the()}"

    def time_fut(self):
        k = self.g.choice(["tomorrow", "dat", "day", "evening", "night", "today", "ab", "right-now", "next"],
                          [8, 2, 3, 2, 2, 4, 1, 1, 1])
        if k == "tomorrow":
            return ["tomorrow"], "tomorrow"
        if k == "dat":
            return ["day-after-tomorrow"], "the day after tomorrow"
        if k == "day":
            d = self.g.pick("DAY")
            return [d.g, "to"], "on " + d.en
        if k == "evening":
            return ["evening", "to"], "in the evening"
        if k == "night":
            return ["night", "to"], "tonight"
        if k == "today":
            return ["today"], "today"
        if k == "ab":
            return ["ab"], "now"
        if k == "next":
            u = self.g.choice([("week", "next week"), ("month", "next month"), ("year", "next year")])
            return ["next", u[0]], u[1]
        return ["right-now"], "right now"

    def time_past(self):
        k = self.g.choice(["today", "morning", "day", "night", "before"], [5, 3, 2, 1, 1])
        if k == "today":
            return ["today"], "today"
        if k == "morning":
            return ["morning"], "in the morning"
        if k == "day":
            d = self.g.pick("DAY")
            return [d.g, "to"], "on " + d.en
        if k == "night":
            return ["night", "to"], "at night"
        return ["before"], "earlier"

    def time_hab(self):
        k = self.g.choice(["always", "morning", "evening", "night", "day", "noon", "everyday"], [3, 4, 3, 2, 3, 1, 2])
        if k == "always":
            return ["always"], "always"
        if k == "morning":
            return ["morning"], "in the morning"
        if k == "evening":
            return ["evening", "to"], "in the evening"
        if k == "night":
            return ["night", "to"], "at night"
        if k == "noon":
            return ["noon", "to"], "at noon"
        if k == "everyday":
            return ["all", "day"], "every day"
        d = self.g.pick("DAY")
        return [d.g, "to"], "on " + plural(d.en)

    def order(self, t: list[str], s: list[str]) -> list[str]:
        """Time first (most often) or right after the subject: both are ordinary Urdu."""
        if not t:
            return s
        return t + s if self.g.chance(0.65) else s + t

    @staticmethod
    def add_time(en: str, t_en: str) -> str:
        if not t_en:
            return en
        if t_en == "always":
            return en
        return f"{en} {t_en}"


TEMPLATES: list[tuple[str, float, object]] = []


def T(name: str, weight: float):
    def deco(fn):
        TEMPLATES.append((name, weight, fn))
        return fn
    return deco


def any_(en: str) -> str:
    """"some tea" -> "any tea" for negatives and questions."""
    return "any " + en[5:] if en.startswith("some ") else en


def S_(en: str) -> str:
    return cap(en.strip()) + "."


def Q_(en: str) -> str:
    return cap(en.strip()) + "?"


# ================================================================================================ copular
@T("cop.person_adj", 9)
def t_person_adj(h: H):
    s = h.subject()
    a = h.g.pick("ADJ_P")
    v = h.g.choice(["plain", "very", "neg", "past", "q", "today", "rho"], [6, 3, 3, 3, 3, 2, 0])
    if a.en.startswith("a ") and v == "very":
        v = "plain"
    if v == "plain":
        return s.direct + [a.g, s.cop()], S_(f"{s.en} {s.be()} {a.en}"), "statement"
    if v == "very":
        return s.direct + ["very", a.g, s.cop()], S_(f"{s.en} {s.be()} very {a.en}"), "statement"
    if v == "neg":
        return s.direct + [a.g, "not", s.cop()], S_(f"{s.en} {s.be()} not {a.en}"), "negative"
    if v == "past":
        return s.direct + [a.g, s.was()], S_(f"{s.en} {s.was_en()} {a.en}"), "statement"
    if v == "today":
        return ["today"] + s.direct + [a.g, s.cop()], S_(f"{s.en} {s.be()} {a.en} today"), "statement"
    h.noq(s)
    return ["what"] + s.direct + [a.g, s.cop()], Q_(f"{s.be()} {s.en} {a.en}"), "question"


@T("cop.person_prof", 6)
def t_person_prof(h: H):
    s = h.subject(pron=0.5, kin=0.5, group=0)
    p = h.g.pick("PROF")
    if s.pl:
        raise Skip
    if getattr(s, "noun", None) is not None and (s.noun.g == p.g or s.noun.g in ("teacher", "doctor(physician)", "principal",
                                                                                "owner", "servant")):
        raise Skip
    if s.gen == "f" and p.g in ("police-officer", "solider", "security-guard", "laborer", "farmer", "servant"):
        raise Skip      # the English words of these signs are masculine ("policeman"): not said of a woman here
    if getattr(s, "noun", None) is not None and p.g in ("student", "monitor(prefect)") and s.noun.g not in YOUNG_KIN:
        raise Skip
    v = h.g.choice(["plain", "neg", "past", "q", "good"], [6, 2, 2, 3, 2])
    if v == "plain":
        return s.direct + [p.g, s.cop()], S_(f"{s.en} {s.be()} {p.a()}"), "statement"
    if v == "neg":
        return s.direct + [p.g, "not", s.cop()], S_(f"{s.en} {s.be()} not {p.a()}"), "negative"
    if v == "past":
        return s.direct + [p.g, s.was()], S_(f"{s.en} {s.was_en()} {p.a()}"), "statement"
    if v == "good":
        return s.direct + ["1", "good", p.g, s.cop()], S_(f"{s.en} {s.be()} a good {p.en}"), "statement"
    h.noq(s)
    return ["what"] + s.direct + [p.g, s.cop()], Q_(f"{s.be()} {s.en} {p.a()}"), "question"


YOUNG_KIN = ("brother", "sister", "son", "daughter", "friend", "brothers-son", "brothers-daughter", "sisters-son",
             "sisters-daughter")


@T("cop.become_prof", 3)
def t_become(h: H):
    s = h.subject(pron=0.6, kin=0.4, group=0)
    if getattr(s, "noun", None) is not None and s.noun.g not in YOUNG_KIN:
        raise Skip
    p = h.g.pick("PROF")
    if p.g in ("patient(sick)", "muslim", "student", "monitor(prefect)", "servant", "laborer") or s.pl:
        raise Skip
    if s.gen == "f" and p.g in ("police-officer", "solider", "security-guard", "farmer"):
        raise Skip
    if getattr(s, "noun", None) is not None and s.noun.g == p.g:
        raise Skip
    v = h.g.choice(["fut", "q", "neg"], [6, 2, 1])
    if v == "fut":
        return s.direct + [p.g, "make", s.fut()], S_(f"{s.en} will become {p.a()}"), "statement"
    if v == "neg":
        return s.direct + [p.g, "not", "make", s.fut()], S_(f"{s.en} will not become {p.a()}"), "negative"
    return ["what"] + s.direct + [p.g, "make", s.fut()], Q_(f"will {s.en} become {p.a()}"), "question"


def any_thing(h: H, material: float = 0.0) -> W:
    c = h.g.choice(["SCHOOL_THING", "THING", "VEHICLE", "FRUIT", "VEG", "FOOD", "DRINK", "ANIMAL", "MATERIAL"],
                   [8, 4, 3, 3, 2, 3, 1.5, 4, material])
    return h.g.pick(c)


HOT_FOOD = ("tea", "coffee", "milk", "soup", "roti", "naan", "samosa", "rice")
COLOR_ADJ = ("black", "white", "red", "blue", "yellow", "pink", "brown", "purple", "grey")


def thing_adj(h: H, w: W):
    """An adjective that suits the thing: (gloss, English)."""
    if w.g in FOODISH:
        opts = [("good", "good", 5), ("spoiled", "bad", 3), ("hot", "hot", 2 if w.g in HOT_FOOD else 0)]
    elif w.g in ANIMALS:
        opts = [("beautiful", "beautiful", 4), ("good", "good", 2), ("ill", "ill", 2), ("weak", "weak", 1), ("lazy", "lazy", 1),
                ("quick", "fast", 3 if w.g in ("horse", "bunny", "dog", "cat", "lion", "monkey", "camel", "rat") else 0),
                ("fearsome", "frightening", 3 if w.g in ("lion", "crocodile", "dog", "elephant", "owl", "rat") else 0),
                ("cunning", "clever", 2 if w.g in ("monkey", "crow", "parrot", "cat", "dog") else 0)]
        if w.g in ("cat", "dog", "cow", "goat", "horse", "bunny", "duck", "pigeon", "chicken", "donkey"):
            opts += [("white", "white", 1), ("black", "black", 1), ("brown", "brown", 1)]
    elif w.g in MACHINES_V:
        opts = [("good", "good", 3), ("new", "new", 5), ("beautiful", "beautiful", 2), ("spoiled", "broken", 4), ("quick", "fast", 3),
                ("safe", "safe", 1), ("red", "red", 1), ("white", "white", 1), ("black", "black", 1), ("blue", "blue", 1),
                ("yellow", "yellow", 1)]
    else:
        opts = [("good", "good", 4), ("new", "new", 6), ("beautiful", "beautiful", 4),
                ("spoiled", "broken", 3 if w.g in MACHINES else 0), ("fashionable", "fashionable", 2 if w.g in CLOTHES else 0),
                ("interesting", "interesting", 4 if w.g in ("book", "story", "newspaper", "photo", "diary") else 0),
                ("necessary", "important", 2 if w.g in ("book", "identity-card", "medication", "application(request)",
                                                        "timetable", "uniform(costume)") else 0),
                ]
        if w.g not in ("newspaper", "story", "photo", "calendar", "timetable", "application(request)", "identity-card", "diary",
                       "ink", "medication", "tree", "plants", "tv", "camera", "tools", "bell", "alarm(clock)", "calculator", "book"):
            opts += [("red", "red", 1), ("white", "white", 1), ("black", "black", 1), ("blue", "blue", 1), ("yellow", "yellow", 1),
                     ("pink", "pink", 0.5), ("brown", "brown", 0.5), ("purple", "purple", 0.3), ("grey", "grey", 0.3)]
    o = h.g.choice(opts, [x[2] for x in opts])
    return o[0], o[1]


@T("cop.this_is", 9)
def t_this_is(h: H):
    w = any_thing(h, material=1.5)
    d = h.g.choice(["it", "that"], [3, 1])
    this = ("these" if w.pl else "this") if d == "it" else ("those" if w.pl else "that")
    cop = "are" if w.pl else "is"
    v = h.g.choice(["plain", "poss", "adj", "color", "neg", "q", "whose", "what"], [5, 5, 3, 2, 2, 2, 2, 0.4])
    if w.g in MATERIALS and v in ("poss", "adj", "color", "whose"):
        return [d, w.g, "ka", "is"], S_(f"{this} {cop} made of {w.en}"), "statement"
    if v == "plain":
        return [d, w.g, cop], S_(f"{this} {cop} {w.a()}"), "statement"
    if v == "poss":
        o = h.owner("i tm we aap he she")
        return [d] + o.of(w) + [w.g, cop], S_(f"{this} {cop} {o.en_poss} {w.en}"), "statement"
    if v == "adj":
        ag, aen = thing_adj(h, w)
        if ag in COLOR_ADJ or ag == "ill":
            raise Skip
        art = (aen + " " + w.en) if w.bare else a_an(aen + " " + w.en)
        return [d, ag, w.g, cop], S_(f"{this} {cop} {art}"), "statement"
    if v == "color":
        if w.g in FOODISH:
            raise Skip
        c = h.g.pick("COLOR")
        art = (c.en + " " + w.en) if w.bare else a_an(c.en + " " + w.en)
        return [d, c.g, w.g, cop], S_(f"{this} {cop} {art}"), "statement"
    if v == "neg":
        return [d, w.g, "not", cop], S_(f"{this} {cop} not {w.a()}"), "negative"
    if v == "q":
        return ["what", d, w.g, cop], Q_(f"{cop} {this} {w.a()}"), "question"
    if v == "whose":
        k = KA[form3(w.gen, w.pl)]
        return [d, w.g, "whom", k, cop], Q_(f"whose {w.en} {cop} {this}"), "question"
    return [d, "what", "is"], Q_(f"what is {'this' if d == 'it' else 'that'}"), "question"


@T("cop.thing_adj", 7)
def t_thing_adj(h: H):
    w = any_thing(h)
    cop = "are" if w.pl else "is"
    ag, a_en = thing_adj(h, w)
    a = W(ag, a_en)
    o = h.g.choice(["det", "poss", "bare"], [4, 4, 1])
    if w.g in ANIMALS and o == "poss" and w.g not in ("cat", "dog", "cow", "goat", "horse", "donkey", "camel", "bunny",
                                                       "parrot", "pigeon", "chicken", "duck", "sparrow", "fish"):
        o = "det"
    if o == "poss":
        ow = h.owner("i tm we aap he she")
        head, en_head = ow.of(w) + [w.g], f"{ow.en_poss} {w.en}"
    elif o == "det":
        d = h.g.choice(["it", "that"])
        head = [d, w.g]
        en_head = (("these " if w.pl else "this ") if d == "it" else ("those " if w.pl else "that ")) + w.en
    else:
        head, en_head = [w.g], w.the()
    v = h.g.choice(["plain", "very", "neg", "past", "q"], [6, 3, 2, 1.5, 2])
    was = "thi" if w.gen == "f" else ("thy" if w.pl else "tha")
    if v == "plain":
        return head + [a.g, cop], S_(f"{en_head} {cop} {a_en}"), "statement"
    if v == "very":
        return head + ["very", a.g, cop], S_(f"{en_head} {cop} very {a_en}"), "statement"
    if v == "neg":
        return head + [a.g, "not", cop], S_(f"{en_head} {cop} not {a_en}"), "negative"
    if v == "past":
        return head + [a.g, was], S_(f"{en_head} {'were' if w.pl else 'was'} {a_en}"), "statement"
    return ["what"] + head + [a.g, cop], Q_(f"{cop} {en_head} {a_en}"), "question"


def _glosses(*classes: str) -> set[str]:
    out = set()
    for c in classes:
        for part in WORDS[c].replace("\n", " ").split(";"):
            if part.strip():
                out.add(part.strip().split(":")[0])
    return out


FOODISH = _glosses("FRUIT", "VEG", "FOOD", "DRINK")
ANIMALS = _glosses("ANIMAL")
MATERIALS = _glosses("MATERIAL")
MACHINES_V = _glosses("VEHICLE")
MACHINES = _glosses("VEHICLE") | {"tv", "camera", "calculator", "alarm(clock)", "bell", "stapler", "gate(noun)", "pen",
                                  "chair", "desk", "sharpener", "ballpoint"}
CLOTHES = {"kameez", "shirt", "trousers", "jeans-pants", "frock", "scarf", "slippers", "uniform(costume)", "bag(noun)"}


@T("cop.color_of", 3)
def t_color_of(h: H):
    w = h.g.pick(h.g.choice(["SCHOOL_THING", "THING", "VEHICLE", "ANIMAL"], [4, 3, 3, 2]))
    if (w.bare and not w.pl) or w.g in ("newspaper", "story", "photo", "calendar", "timetable", "application(request)",
                                        "identity-card", "diary", "tree", "plants", "tv", "camera", "tools", "bell",
                                        "alarm(clock)", "calculator", "book", "stapler", "meter-rod") or \
            (w.g in ANIMALS and w.g not in ("cat", "dog", "cow", "goat", "horse", "bunny", "duck", "pigeon", "chicken", "parrot")):
        raise Skip
    c = h.g.pick("COLOR")
    o = h.owner("i tm we aap he she")
    head, en_head = o.of(w, True) + [w.g], f"{o.en_poss} {w.en}"
    v = h.g.choice(["is", "what", "like"], [5, 2, 2])
    if v == "is":
        return head + ["ka", "color", c.g, "is"], S_(f"the colour of {en_head} is {c.en}"), "statement"
    if v == "what":
        return head + ["ka", "color", "what", "is"], Q_(f"what is the colour of {en_head}"), "question"
    e = h.pron("i we tm aap he she")
    return e.dat() + [c.g, "color", "admire", "is"], S_(f"{e.en} {e.pres('like')} the colour {c.en}"), "statement"


@T("cop.where_thing", 6)
def t_loc_thing(h: H):
    w = h.g.pick(h.g.choice(["SCHOOL_THING", "THING"], [3, 1]))
    if w.g in ("chair", "desk", "closet", "gate(noun)", "tree", "tv", "bell", "calendar", "timetable"):
        raise Skip
    cont = h.g.choice([("bag(noun)", "in", "in the bag"), ("desk", "at", "on the table"), ("chair", "at", "on the chair"),
                       ("closet", "in", "in the cupboard"), ("classroom", "in", "in the classroom"),
                       ("house", "in", "at home"), ("school", "in", "at school"), ("car", "in", "in the car"),
                       ("office", "in", "in the office"), ("library", "in", "in the library"),
                       ("here", None, "here"), ("there", None, "there")], [5, 5, 2, 3, 3, 3, 2, 1, 1, 1, 2, 2])
    if cont[0] == w.g:
        raise Skip
    o = h.owner("i tm we aap he she")
    head, en_head = o.of(w) + [w.g], f"{o.en_poss} {w.en}"
    cop = "are" if w.pl else "is"
    was = "thi" if w.gen == "f" else ("thy" if w.pl else "tha")
    loc = [cont[0]] + ([cont[1]] if cont[1] else [])
    v = h.g.choice(["plain", "neg", "past", "q"], [6, 2, 2, 2])
    if v == "plain":
        return head + loc + [cop], S_(f"{en_head} {cop} {cont[2]}"), "statement"
    if v == "neg":
        return head + loc + ["not", cop], S_(f"{en_head} {cop} not {cont[2]}"), "negative"
    if v == "past":
        return head + loc + [was], S_(f"{en_head} {'were' if w.pl else 'was'} {cont[2]}"), "statement"
    return ["what"] + head + loc + [cop], Q_(f"{cop} {en_head} {cont[2]}"), "question"


@T("cop.person_in_place", 6)
def t_loc_person(h: H):
    s = h.subject(pron=0.35, kin=0.45)
    w, c = h.place()
    if w.g in ("mountain", "river", "sea", "canal", "graveyard", "tomb"):
        raise Skip
    loc_en = h.in_place_en(w, c)
    v = h.g.choice(["plain", "neg", "past", "q", "today"], [6, 2, 3, 2, 2])
    if v == "plain":
        return s.direct + [w.g, "in", s.cop()], S_(f"{s.en} {s.be()} {loc_en}"), "statement"
    if v == "neg":
        return s.direct + [w.g, "in", "not", s.cop()], S_(f"{s.en} {s.be()} not {loc_en}"), "negative"
    if v == "past":
        return s.direct + [w.g, "in", s.was()], S_(f"{s.en} {s.was_en()} {loc_en}"), "statement"
    if v == "today":
        return ["today"] + s.direct + [w.g, "in", s.cop()], S_(f"{s.en} {s.be()} {loc_en} today"), "statement"
    return ["what"] + s.direct + [w.g, "in", s.cop()], Q_(f"{s.be()} {s.en} {loc_en}"), "question"


@T("cop.place_adj", 5)
def t_place_adj(h: H):
    w, c = h.place()
    if c == "LANDMARK" and h.g.chance(0.5):
        city = LANDMARK_CITY[w.g]
        cw = next(x for x in h.g.classes["CITY"].items if x.g == city)
        return [w.g, cw.g, "in", "is"], S_(f"{w.en} is in {cw.en}"), "statement"
    a = h.g.pick("ADJ_PLACE")
    if c in ("CITY", "COUNTRY", "LANDMARK") and a.g in ("new", "shut", "near", "deserted", "good"):
        raise Skip
    if a.g == "shut" and w.g in ("house", "village", "city", "river", "sea", "canal", "mountain", "jungle",
                                 "wedding", "meeting(noun)", "feast", "graveyard", "ground(land)", "bus-stop"):
        raise Skip
    if w.g in ("wedding", "meeting(noun)", "feast", "exhibition"):
        raise Skip
    cop = "are" if w.pl else "is"
    o = h.g.choice(["bare", "poss"], [3, 2]) if c == "PLACE" and w.g in (
        "school", "house", "office", "college", "university", "village", "city", "shop", "classroom", "hostel",
        "factory", "garden") else "bare"
    if o == "poss":
        ow = h.owner("i tm we aap he she")
        head, en_head = ow.of(w) + [w.g], f"{ow.en_poss} {'house' if w.g == 'house' else w.en}"
    else:
        head, en_head = [w.g], ("home" if w.g == "house" else (w.en if c != "PLACE" else w.the()))
    v = h.g.choice(["plain", "very", "neg", "q", "from"], [6, 3, 2, 2, 2])
    if v == "from":
        if a.g not in ("near", "far"):
            raise Skip
        w2, c2 = h.place()
        if w2.g == w.g or w2.g in ("wedding", "meeting(noun)", "feast", "exhibition"):
            raise Skip
        e2 = "home" if w2.g == "house" else (w2.en if c2 != "PLACE" else w2.the())
        return head + [w2.g, "from", a.g, cop], S_(f"{en_head} {cop} {'near' if a.g == 'near' else 'far from'} {e2}"), "statement"
    if v == "plain":
        return head + [a.g, cop], S_(f"{en_head} {cop} {a.en}"), "statement"
    if v == "very":
        if a.g == "shut":
            raise Skip
        return head + ["very", a.g, cop], S_(f"{en_head} {cop} very {a.en}"), "statement"
    if v == "neg":
        return head + [a.g, "not", cop], S_(f"{en_head} {cop} not {a.en}"), "negative"
    return ["what"] + head + [a.g, cop], Q_(f"{cop} {en_head} {a.en}"), "question"


@T("cop.city_facts", 3)
def t_city(h: H):
    v = h.g.choice(["prov", "famous", "country", "from", "our"], [4, 3, 2, 4, 1])
    if v == "prov":
        c = h.g.pick("CITY")
        if c.g not in CITY_PROVINCE:
            raise Skip
        p = next(x for x in h.g.classes["PROVINCE"].items if x.g == CITY_PROVINCE[c.g])
        if h.g.chance(0.25):
            return ["what", c.g, p.g, "in", "is"], Q_(f"is {c.en} in {p.en}"), "question"
        return [c.g, p.g, "in", "is"], S_(f"{c.en} is in {p.en}"), "statement"
    if v == "famous":
        c = h.g.pick("CITY")
        a = h.g.choice([("famous", "famous"), ("beautiful", "beautiful"), ("new", "new")], [4, 4, 0.5])
        return [c.g, "1", a[0], "city", "is"], S_(f"{c.en} is {a_an(a[1])} city"), "statement"
    if v == "country":
        c = h.g.pick("COUNTRY")
        if c.g == "dubai":
            raise Skip
        if c.g == "p(double-handed-letter)":
            return [c.g, "hmara", "country(homeland)", "is"], S_("Pakistan is our country"), "statement"
        return [c.g, "1", "country(homeland)", "is"], S_(f"{c.en} is a country"), "statement"
    if v == "from":
        s = h.subject(pron=0.6, kin=0.3)
        c = h.g.pick(h.g.choice(["CITY", "COUNTRY", "PROVINCE"], [5, 2, 2]))
        k = h.g.choice(["plain", "q", "neg"], [5, 2, 1])
        if k == "plain":
            return s.direct + [c.g, "from", s.cop()], S_(f"{s.en} {s.be()} from {c.en}"), "statement"
        if k == "neg":
            return s.direct + [c.g, "from", "not", s.cop()], S_(f"{s.en} {s.be()} not from {c.en}"), "negative"
        return ["what"] + s.direct + [c.g, "from", s.cop()], Q_(f"{s.be()} {s.en} from {c.en}"), "question"
    p = h.g.pick("PROVINCE")
    k = h.g.choice(["is", "our", "q", "big"], [4, 3, 2, 0])
    if k == "is":
        return [p.g, "1", "province", "is"], S_(f"{p.en} is a province"), "statement"
    if k == "our":
        return [p.g, "hmary", "country(homeland)", "ka", "1", "province", "is"], S_(f"{p.en} is a province of our country"), "statement"
    return ["what", p.g, "1", "province", "is"], Q_(f"is {p.en} a province"), "question"


@T("cop.kin_count", 3)
def t_kin_count(h: H):
    o = h.owner("i tm we aap he she")
    k = h.g.choice([("brother", "brother", "m"), ("sister", "sister", "f"), ("son", "son", "m"), ("daughter", "daughter", "f"),
                    ("friend", "friend", "m"), ("chcha", "uncle", "m"), ("phuphi", "aunt", "f"), ("khalh", "aunt", "f"),
                    ("mamon", "uncle", "m")], [5, 5, 2, 2, 3, 1, 1, 1, 1])
    n = h.g.pick("NUM")
    w = W(k[0], k[1], k[2] + "p")
    if h.g.chance(0.2):
        w1 = W(k[0], k[1], k[2])
        return o.of(w1) + ["1", k[0], "is"], S_(f"{o.en} {o.have_en()} one {k[1]}"), "statement"
    return o.of(w) + [n.g, k[0], "are"], S_(f"{o.en} {o.have_en()} {n.en} {plural(k[1])}"), "statement"


@T("cop.age", 2)
def t_age(h: H):
    o = h.owner("i tm we aap he she") if h.g.chance(0.5) else h.kin()
    n = h.g.pick("NUM")
    age = W("age", "age", "f")
    if h.g.chance(0.2):
        return o.of(age) + ["age", "what", "is"], Q_(f"how old {o.be()} {o.en}"), "question"
    return o.of(age) + ["age", n.g, "year", "is"], S_(f"{o.en} {o.be()} {n.en} years old"), "statement"


@T("cop.there_are", 5)
def t_there_are(h: H):
    v = h.g.choice(["room", "garden", "zoo", "bag", "week", "market"], [4, 3, 3, 3, 0.5, 3])
    if v == "week":
        return ["week", "in", "7", "day", "are"], S_("there are seven days in a week"), "statement"
    n = h.g.pick("NUM")
    many = h.g.chance(0.35)
    q = ["very"] if many else [n.g]
    q_en = "many" if many else n.en
    if v == "room":
        w = h.g.choice([("chair", "chairs"), ("desk", "tables"), ("student", "students"), ("boy", "boys"), ("girl", "girls"),
                        ("book", "books"), ("closet", "cupboards"), ("gate(noun)", "doors"), ("photo", "pictures")])
        return ["classroom", "in"] + q + [w[0], "are"], S_(f"there are {q_en} {w[1]} in the classroom"), "statement"
    if v == "garden":
        w = h.g.choice([("tree", "trees"), ("flower", "flowers"), ("plants", "plants"), ("sparrow", "sparrows"),
                        ("parrot", "parrots"), ("pigeon", "pigeons"), ("crow", "crows")])
        pl = h.g.choice([("garden", "the garden"), ("jungle", "the forest"), ("village", "the village"),
                         ("school", "the school")], [5, 2, 2, 1])
        return [pl[0], "in"] + q + [w[0], "are"], S_(f"there are {q_en} {w[1]} in {pl[1]}"), "statement"
    if v == "zoo":
        a = h.g.pick("ANIMAL")
        pl = ("zoo", "the zoo") if a.g not in ("cow", "goat", "chicken", "cat", "dog", "rat", "crow", "sparrow") else \
            ("village", "the village")
        return [pl[0], "in"] + q + [a.g, "are"], S_(f"there are {q_en} {plural(a.en, _IRR)} in {pl[1]}"), "statement"
    if v == "bag":
        o = h.owner("i tm we aap he she")
        w = h.g.choice([("book", "books"), ("notebook", "notebooks"), ("pen", "pens"), ("pencil", "pencils"),
                        ("toffee", "toffees"), ("biscuit", "biscuits"), ("apple", "apples"), ("photo", "pictures")])
        bag = W("bag(noun)", "bag", "m")
        return o.of(bag, True) + ["bag(noun)", "in"] + q + [w[0], "are"], S_(f"there are {q_en} {w[1]} in {o.en_poss} bag"), "statement"
    w = h.g.pick(h.g.choice(["FRUIT", "VEG"]))
    if w.bare and not w.pl:
        return ["market", "in", w.g, "is"], S_(f"there is {w.en} in the market"), "statement"
    if w.pl:
        return ["market", "in", "very", w.g, "are"], S_(f"there are many {w.en} in the market"), "statement"
    return ["market", "in", "very", w.g, "are"], S_(f"there are many {plural(w.en, _IRR)} in the market"), "statement"


@T("cop.calendar", 5)
def t_calendar(h: H):
    v = h.g.choice(["today_day", "date", "event_when", "event_day", "event_month", "season", "prayer", "closed", "holiday"],
                   [4, 2, 4, 4, 2, 3, 2, 3, 3])
    if v == "today_day":
        t = h.g.choice([("today", "today is"), ("tomorrow", "tomorrow is"), ("day-after-tomorrow", "the day after tomorrow is")],
                       [5, 3, 1])
        d = h.g.pick("DAY")
        k = h.g.choice(["plain", "q", "neg"], [5, 2, 1])
        if k == "plain":
            return [t[0], d.g, "is"], S_(f"{t[1]} {d.en}"), "statement"
        if k == "neg":
            return [t[0], d.g, "not", "is"], S_(f"{t[1]} not {d.en}"), "negative"
        return ["what", t[0], d.g, "is"], Q_(f"is {t[1][:-3]} {d.en}"), "question"
    if v == "date":
        n = h.g.pick("NUM")
        m = h.g.pick("MONTH")
        return ["today", n.g, m.g, "is"], S_(f"today is the {ORD[n.en]} of {m.en}"), "statement"
    e = h.g.pick("EVENT")
    cop = "is"
    if v == "event_when":
        o = h.owner("i tm we aap he she")
        if e.g in ("examination", "holiday", "wedding", "birthday", "meeting(noun)", "result") and h.g.chance(0.5):
            return o.of(e) + [e.g, "when", cop], Q_(f"when is {o.en_poss} {e.en}"), "question"
        if e.g == "birthday":
            raise Skip
        return [e.g, "when", cop], Q_(f"when is {e.the()}"), "question"
    if v == "event_day":
        if e.g in ("birthday", "result", "salat"):
            ow = h.owner("i tm we aap he she")
            if e.g == "salat":
                raise Skip
            head, en_head = ow.of(e) + [e.g], f"{ow.en_poss} {e.en}"
        else:
            head, en_head = [e.g], e.the()
        t = h.g.choice(["today", "tomorrow", "dat", "day"], [3, 4, 1, 3])
        if t == "day":
            d = h.g.pick("DAY")
            return head + [d.g, "to", cop], S_(f"{en_head} is on {d.en}"), "statement"
        tg, te = {"today": ("today", "today"), "tomorrow": ("tomorrow", "tomorrow"),
                  "dat": ("day-after-tomorrow", "the day after tomorrow")}[t]
        if h.g.chance(0.2):
            return [tg] + head + ["not", cop], S_(f"{en_head} is not {te}"), "negative"
        return [tg] + head + [cop], S_(f"{en_head} is {te}"), "statement"
    if v == "event_month":
        if e.g in ("break(pause)", "assembly(congregation)", "salat", "meeting(noun)", "result", "drama", "program"):
            raise Skip
        m = h.g.pick("MONTH")
        if e.g == "birthday":
            ow = h.owner("i tm we aap he she")
            return ow.of(e) + [e.g, m.g, "in", cop], S_(f"{ow.en_poss} birthday is in {m.en}"), "statement"
        return [e.g, m.g, "in", cop], S_(f"{e.the()} is in {m.en}"), "statement"
    if v == "season":
        m = h.g.pick("MONTH")
        hot = m.g in ("may(month)", "june", "july", "august(month)", "april(month)", "s(double-handed-letter)")
        cold = m.g in ("december", "january", "february", "n(double-handed-letter)")
        if hot:
            return [m.g, "in", "very", "heat(noun)", "is"], S_(f"it is very hot in {m.en}"), "statement"
        if cold:
            return [m.g, "in", "very", "cold", "is"], S_(f"it is very cold in {m.en}"), "statement"
        s = h.g.choice([("spring(season)", "spring"), ("autumn", "autumn")]) if m.g in (
            "march(month)", "o(single-handed-letter)") else None
        if not s:
            raise Skip
        if (m.g == "march(month)") != (s[0] == "spring(season)"):
            raise Skip
        return [m.g, "in", s[0], "is"], S_(f"it is {s[1]} in {m.en}"), "statement"
    if v == "prayer":
        p = h.g.pick("PRAYER")
        k = h.g.choice(["time", "q", "ab"], [4, 2, 3])
        if k == "time":
            return [p.g, "ka", "time", "is"], S_(f"it is time for the {p.en} prayer"), "statement"
        if k == "ab":
            return ["ab", p.g, "ka", "time", "is"], S_(f"it is time for the {p.en} prayer now"), "statement"
        return ["what", p.g, "ka", "time", "is"], Q_(f"is it time for the {p.en} prayer"), "question"
    if v == "closed":
        pl = h.g.choice([("school", "the school"), ("bank(institution)", "the bank"), ("market", "the market"),
                         ("office", "the office"), ("library", "the library"), ("shop", "the shop"),
                         ("museum", "the museum"), ("zoo", "the zoo"), ("road", "the road"),
                         ("post-office", "the post office"), ("factory", "the factory"), ("college", "the college"),
                         ("university", "the university"), ("hospital", "the hospital")])
        t = h.g.choice([(["today"], "today"), (["tomorrow"], "tomorrow"), ([], ""), ("day", "")], [5, 3, 2, 3])
        if t[0] == "day":
            d = h.g.pick("DAY")
            return [d.g, "to", pl[0], "shut", "is"], S_(f"{pl[1]} is closed on {d.en}"), "statement"
        if h.g.chance(0.2):
            return t[0] + [pl[0], "shut", "not", "is"], S_(f"{pl[1]} is not closed {t[1]}"), "negative"
        return t[0] + [pl[0], "shut", "is"], S_(f"{pl[1]} is closed {t[1]}"), "statement"
    t = h.g.choice(["today", "tomorrow", "day", "month"], [4, 4, 4, 1])
    if t == "day":
        d = h.g.pick("DAY")
        if h.g.chance(0.3):
            return ["what", d.g, "to", "holiday", "is"], Q_(f"is {d.en} a holiday"), "question"
        return [d.g, "to", "holiday", "is"], S_(f"{d.en} is a holiday"), "statement"
    if t == "month":
        m = h.g.pick("MONTH")
        return [m.g, "in", "school", "of(ki)", "holiday", "is"], S_(f"there are school holidays in {m.en}"), "statement"
    te = t
    k = h.g.choice(["plain", "neg", "q"], [5, 2, 2])
    if k == "plain":
        return [t, "holiday", "is"], S_(f"{te} is a holiday"), "statement"
    if k == "neg":
        return [t, "holiday", "not", "is"], S_(f"{te} is not a holiday"), "negative"
    return ["what", t, "holiday", "is"], Q_(f"is {te} a holiday"), "question"


@T("cop.weather", 4)
def t_weather(h: H):
    t = h.g.choice([(["today"], "today", "is"), ([], "", "is"), (["tomorrow"], "tomorrow", "will be")], [6, 2, 0])
    v = h.g.choice(["adj", "hot", "cold", "rain", "how", "sky", "place"], [4, 3, 3, 3, 2, 2, 3])
    if v == "adj":
        a = h.g.choice([("good", "good"), ("pleasant", "pleasant"), ("spoiled", "bad"), ("hot", "hot"), ("beautiful", "lovely")])
        if h.g.chance(0.25):
            return t[0] + ["weather", "very", a[0], "is"], S_(f"the weather is very {a[1]} {t[1]}"), "statement"
        if h.g.chance(0.2):
            return t[0] + ["weather", a[0], "not", "is"], S_(f"the weather is not {a[1]} {t[1]}"), "negative"
        return t[0] + ["weather", a[0], "is"], S_(f"the weather is {a[1]} {t[1]}"), "statement"
    if v in ("hot", "cold"):
        g_, e_ = ("heat(noun)", "hot") if v == "hot" else ("cold", "cold")
        k = h.g.choice(["very", "plain", "neg", "q"], [4, 3, 2, 2])
        if k == "very":
            return t[0] + ["very", g_, "is"], S_(f"it is very {e_} {t[1]}"), "statement"
        if k == "plain":
            return t[0] + [g_, "is"], S_(f"it is {e_} {t[1]}"), "statement"
        if k == "neg":
            return t[0] + [g_, "not", "is"], S_(f"it is not {e_} {t[1]}"), "negative"
        return ["what"] + t[0] + [g_, "is"], Q_(f"is it {e_} {t[1]}"), "question"
    if v == "rain":
        w = h.g.choice([("rain", "rain"), ("storm", "a storm"), ("hailstorm", "a hailstorm")], [5, 2, 1])
        c, ce = h.g.choice([("lahore", "Lahore"), ("murree", "Murree"), ("islamabad", "Islamabad"),
                            ("k(double-handed-letter)", "Karachi"), ("village", "the village"), ("city", "the city"),
                            ("peshawar", "Peshawar"), ("q(double-handed-letter)", "Quetta"), ("multan", "Multan")])
        if h.g.chance(0.25):
            return t[0] + [c, "in", w[0], "not", "is"], S_(f"there is no {w[0]} in {ce} {t[1]}"), "negative"
        return t[0] + [c, "in", w[0], "is"], S_(f"there is {w[1]} in {ce} {t[1]}"), "statement"
    if v == "how":
        k = h.g.choice(["now", "place"])
        if k == "now":
            return t[0] + ["weather", "kesa", "is"], Q_(f"how is the weather {t[1]}"), "question"
        c = h.g.pick("CITY")
        return [c.g, "ka", "weather", "kesa", "is"], Q_(f"how is the weather in {c.en}"), "question"
    if v == "sky":
        k = h.g.choice([(["sky", "blue", "is"], "the sky is blue"), (["sky", "in", "rainbow", "is"], "there is a rainbow in the sky"),
                        (["sky", "in", "stars", "are"], "there are stars in the sky"), (["sky", "in", "moon", "is"], "the moon is in the sky"),
                        (["sky", "in", "sun", "is"], "the sun is in the sky"), (["night", "to", "sky", "in", "stars", "are"],
                                                                               "there are stars in the sky at night"),
                        (["sun", "very", "hot", "is"], "the sun is very hot"), (["moon", "very", "beautiful", "is"], "the moon is very beautiful"),
                        (["air", "very", "cold", "is"], "the wind is very cold"), (["rainbow", "very", "beautiful", "is"], "the rainbow is very beautiful")])
        return list(k[0]), S_(k[1]), "statement"
    c = h.g.pick("CITY")
    a = h.g.choice([("good", "good"), ("pleasant", "pleasant"), ("hot", "hot"), ("spoiled", "bad")])
    return [c.g, "ka", "weather", a[0], "is"], S_(f"the weather in {c.en} is {a[1]}"), "statement"


@T("cop.who_what", 4)
def t_who(h: H):
    v = h.g.choice(["who_that", "who_role", "who_are", "how_kin", "how_thing", "how_event"], [2, 4, 1, 4, 3, 3])
    if v == "who_that":
        w = h.g.pick("PERSON")
        d = h.g.choice([("that", "that"), ("it", "this")])
        return [d[0], w.g, "who", "is"], Q_(f"who is {d[1]} {w.en}"), "question"
    if v == "who_role":
        o = h.owner("tm aap he she we")
        w = h.g.choice([W("teacher", "teacher"), W("friend", "friend"), W("doctor(physician)", "doctor"),
                        W("monitor(prefect)", "class monitor"), W("principal", "principal"), W("owner", "boss"),
                        W("lawyer", "lawyer"), W("neighbors", "neighbour")])
        return o.of(w) + [w.g, "who", "is"], Q_(f"who is {o.en_poss} {w.en}"), "question"
    if v == "who_are":
        s = h.pron("tm aap he she they")
        return s.direct + ["who", s.cop()], Q_(f"who {s.be()} {s.en}"), "question"
    if v == "how_kin":
        s = h.kin(kinds="tm aap he she")
        how = "kesi" if s.gen == "f" else "kesa"
        return s.direct + [how, "is"], Q_(f"how is {s.en}"), "question"
    if v == "how_thing":
        o = h.owner("tm aap he she we")
        w = h.g.pick(h.g.choice(["SCHOOL_THING", "THING", "VEHICLE"], [3, 2, 2]))
        if w.g in ("ink", "medication", "gold", "silver", "coal", "clay", "iron(metal)", "china-clay", "limestone",
                   "application(request)", "identity-card", "timetable", "calendar", "bell"):
            raise Skip
        how = "kesi" if w.gen == "f" else ("kesy" if w.pl else "kesa")
        return o.of(w) + [w.g, how, "are" if w.pl else "is"], Q_(f"how {'are' if w.pl else 'is'} {o.en_poss} {w.en}"), "question"
    e = h.g.pick("EVENT")
    if e.g in ("holiday", "break(pause)", "hajj", "salat", "assembly(congregation)"):
        raise Skip
    how = "kesi" if e.gen == "f" else "kesa"
    was = "thi" if e.gen == "f" else "tha"
    if h.g.chance(0.5):
        return [e.g, how, was], Q_(f"how was {e.the()}"), "question"
    a = h.g.choice([("good", "good"), ("very", "very good"), ("spoiled", "bad"), ("interesting", "interesting")])
    mid = ["very", "good"] if a[0] == "very" else [a[0]]
    return [e.g] + mid + [was], S_(f"{e.the()} was {a[1]}"), "statement"


# ================================================================================================ like / need
def likeable(h: H):
    c = h.g.choice(["FRUIT", "VEG", "FOOD", "DRINK", "ANIMAL", "SUBJECT", "COLOR", "MISC"], [5, 2, 6, 4, 4, 4, 2, 4])
    if c == "MISC":
        return h.g.choice([W("movie", "films", "fpM"), W("cartoon", "cartoons", "mpM"), W("drama", "dramas", "mpM"),
                           W("sports", "sports", "mpM"), W("flower", "flowers", "mpM"), W("story", "stories", "fpM"),
                           W("rain", "rain", "fM"), W("workout", "exercise", "fM"), W("stroll", "walks", "fM"),
                           W("spring(season)", "spring", "fM"), W("joke", "jokes", "mpM"), W("fashion", "fashion", "mM"),
                           W("stars", "the stars", "mpM"), W("sea", "the sea", "mM"), W("mountain", "the mountains", "mpM"),
                           W("village", "the village", "mM"), W("school", "school", "mM"), W("book", "books", "fpM"),
                           W("fruit", "fruit", "mM"), W("vegetables", "vegetables", "fpM"), W("calm", "peace and quiet", "mM"),
                           W("autumn", "autumn", "fM"), W("moon", "the moon", "mM"), W("conversation", "talking", "fM")]), c
    return h.g.pick(c), c


@T("dat.like", 10)
def t_like(h: H):
    s = h.subject(pron=0.55, kin=0.35)
    w, c = likeable(h)
    if c == "COLOR":
        obj, obj_en = [w.g, "color"], f"the colour {w.en}"
    elif c in ("FRUIT", "VEG", "ANIMAL"):
        obj, obj_en = [w.g], w.pls()
    else:
        obj, obj_en = [w.g], w.en
    v = h.g.choice(["plain", "very", "neg", "q", "what", "and", "hab"], [6, 3, 3, 3, 1.5, 3, 2])
    cop = "are" if (w.pl or (c in ("FRUIT", "VEG", "ANIMAL") and not w.bare)) else "is"
    if v == "plain":
        return s.dat() + obj + ["admire", cop], S_(f"{s.en} {s.pres('like')} {obj_en}"), "statement"
    if v == "very":
        return s.dat() + obj + ["very", "admire", cop], S_(f"{s.en} {s.pres('like')} {obj_en} very much"), "statement"
    if v == "neg":
        return s.dat() + obj + ["admire", "not", cop], S_(f"{s.en} {s.do_en()} not like {obj_en}"), "negative"
    if v == "q":
        h.noq(s)
        return ["what"] + s.dat() + obj + ["admire", cop], Q_(f"{s.do_en()} {s.en} like {obj_en}"), "question"
    if v == "what":
        return s.dat() + ["what", "admire", "is"], Q_(f"what {s.do_en()} {s.en} like"), "question"
    if v == "hab":
        return s.direct + obj + ["admire", s.hab(), s.cop()], S_(f"{s.en} {s.pres('like')} {obj_en}"), "statement"
    w2, c2 = likeable(h)
    if c2 != c or w2.g == w.g or c in ("COLOR", "MISC"):
        raise Skip
    e2 = w2.pls() if c in ("FRUIT", "VEG", "ANIMAL") else w2.en
    return s.dat() + [w.g, "and", w2.g, "admire", "are"], S_(f"{s.en} {s.pres('like')} {obj_en} and {e2}"), "statement"


def needable(h: H) -> tuple[list[str], str, W]:
    c = h.g.choice(["SCHOOL_THING", "THING", "VEHICLE", "MISC"], [6, 2, 1.5, 6])
    if c == "MISC":
        w = h.g.choice([W("medication", "medicine", "fM"), W("help", "help", "fM"), W("relax", "rest", "mM"),
                        W("time", "time", "mM"), W("loan", "a loan", "mM"), W("suggestion", "advice", "mM"),
                        W("approval", "permission", "fM"), W("information", "information", "fM"),
                        W("doctor(physician)", "a doctor", "mM"), W("holiday", "a holiday", "fM"), W("duty", "a job", "fM"),
                        W("milk", "milk", "mM"), W("sugar", "sugar", "fM"), W("flour", "flour", "mM"), W("salt", "salt", "mM"),
                        W("lawyer", "a lawyer", "mM"), W("servant", "a servant", "mM"), W("tea", "tea", "fM"),
                        W("friend", "a friend", "mM"), W("teacher", "a teacher", "mM"), W("house", "a house", "mM")])
        return [w.g], w.en, w
    w = h.g.pick(c)
    if w.g in ("tree", "flower", "plants", "gold", "silver", "coal", "clay", "iron(metal)", "china-clay", "limestone",
               "fighter-jet", "ship(boat)", "airplane", "donkey-cart", "bell", "gate(noun)", "story", "photo"):
        raise Skip
    if h.g.chance(0.3) and not w.bare:
        return ["new", w.g], a_an("new " + w.en), w
    return [w.g], w.a(), w


@T("dat.need", 7)
def t_need(h: H):
    s = h.subject(pron=0.55, kin=0.35)
    obj, obj_en, w = needable(h)
    v = h.g.choice(["plain", "neg", "q", "what", "very"], [6, 2.5, 2.5, 0.8, 1.5])
    if v == "plain":
        return s.dat() + obj + ["of(ki)", "necessary", "is"], S_(f"{s.en} {s.pres('need')} {obj_en}"), "statement"
    if v == "very":
        return s.dat() + obj + ["of(ki)", "very", "necessary", "is"], S_(f"{s.en} really {s.pres('need')} {obj_en}"), "statement"
    if v == "neg":
        return s.dat() + obj + ["of(ki)", "necessary", "not", "is"], S_(f"{s.en} {s.do_en()} not need {obj_en}"), "negative"
    if v == "q":
        h.noq(s)
        return ["what"] + s.dat() + obj + ["of(ki)", "necessary", "is"], Q_(f"{s.do_en()} {s.en} need {obj_en}"), "question"
    return s.dat() + ["whom", "of(ki)", "necessary", "is"], Q_(f"what {s.do_en()} {s.en} need"), "question"


@T("dat.feel", 5)
def t_feel(h: H):
    s = h.subject(pron=0.55, kin=0.35)
    v = h.g.choice(["thirst", "worry", "hate", "fond", "ache", "proud", "hurry", "anger", "fun", "trouble"],
                   [3, 4, 4, 4, 2, 2, 2, 2, 2, 2])
    if v == "thirst":
        if h.g.chance(0.25):
            return ["what"] + s.dat() + ["thirst", "is"], Q_(f"{s.be()} {s.en} thirsty"), "question"
        return s.dat() + (["very"] if h.g.chance(0.3) else []) + ["thirst", "is"], S_(f"{s.en} {s.be()} thirsty"), "statement"
    if v == "worry":
        o = h.g.choice([("examination", "the exam", "of(ki)"), ("result", "the result", "of(ki)"), ("duty", "the job", "of(ki)"),
                        ("work", "work", "of(ki)"), ("loan", "the loan", "of(ki)"), ("medication", "the medicine", "of(ki)"),
                        ("wedding", "the wedding", "of(ki)"), ("inflation(economic)", "rising prices", "of(ki)"),
                        ("rain", "the rain", "of(ki)"), ("weather", "the weather", "of(ki)")])
        if h.g.chance(0.25):
            return s.dat() + [o[0], o[2], "worry", "not", "is"], S_(f"{s.en} {s.be()} not worried about {o[1]}"), "negative"
        return s.dat() + [o[0], o[2], "worry", "is"], S_(f"{s.en} {s.be()} worried about {o[1]}"), "statement"
    if v == "hate":
        b = h.g.pick("BAD_THING")
        if b.g in ("poverty", "damage", "trouble", "penalty", "enemy", "inflation(economic)", "rumor", "nonsense",
                   "excuse(justification)", "spy", "rebellion", "sin", "defamation", "snatch", "workshy", "extravagant"):
            raise Skip
        return s.dat() + [b.g, "from", "hate", "is"], S_(f"{s.en} {s.pres('hate')} {b.en}"), "statement"
    if v == "fond":
        o = h.g.choice([("sports", "sports"), ("science", "science"), ("art", "art"), ("book", "books"), ("movie", "films"),
                        ("story", "stories"), ("stroll", "going for walks"), ("workout", "exercise"), ("fashion", "fashion"),
                        ("urdu", "Urdu"), ("english(language)", "English"), ("accounting", "maths"), ("drama", "dramas"),
                        ("photo", "photography"), ("plants", "plants"), ("flower", "flowers"), ("cartoon", "cartoons")])
        if h.g.chance(0.2):
            return ["what"] + s.dat() + [o[0], "ka", "interesting", "is"], Q_(f"{s.be()} {s.en} fond of {o[1]}"), "question"
        return s.dat() + [o[0], "ka", "interesting", "is"], S_(f"{s.en} {s.be()} fond of {o[1]}"), "statement"
    if v == "ache":
        if h.g.chance(0.3):
            return ["what"] + s.dat() + ["ache", "is"], Q_(f"{s.be()} {s.en} in pain"), "question"
        return s.dat() + (["very"] if h.g.chance(0.4) else []) + ["ache", "is"], S_(f"{s.en} {s.be()} in pain"), "statement"
    if v == "proud":
        k = h.kin(owner=s if s.pron in ("i(me)", "we", "tm", "aap") else None)
        if s.pron is None:
            raise Skip
        return s.dat() + k.obl + ["at", "proud", "is"], S_(f"{s.en} {s.be()} proud of {k.en}"), "statement"
    if v == "hurry":
        if h.g.chance(0.3):
            return s.dat() + ["hurry", "not", "is"], S_(f"{s.en} {s.be()} not in a hurry"), "negative"
        return s.dat() + ["hurry", "is"], S_(f"{s.en} {s.be()} in a hurry"), "statement"
    if v == "anger":
        o = h.subject(pron=0.3, kin=0.5)
        if o.en == s.en or (o.pron and o.pron == s.pron):
            raise Skip
        at = o.obl + ["at"] if o.pron not in ("i(me)",) else ["me", "at"]
        return s.dat() + at + ["anger", "is"], S_(f"{s.en} {s.be()} angry with {o.en_obj}"), "statement"
    if v == "fun":
        pl = h.g.choice([("school", "at school"), ("wedding", "at the wedding"), ("village", "in the village"),
                         ("garden", "in the garden"), ("zoo", "at the zoo"), ("murree", "in Murree"),
                         ("ground(land)", "in the field"), ("feast", "at the feast")])
        return s.dat() + [pl[0], "in", "very", "fun", "aaia(came)"], S_(f"{s.en} had a lot of fun {pl[1]}"), "statement"
    return s.dat() + ["1", "trouble", "is"], S_(f"{s.en} {s.have_en()} a problem"), "statement"


# ================================================================================================ go / come
def go_bits(h: H, s: Subj):
    """Optional companion / vehicle / purpose in front of the place."""
    w, c = h.place()
    pre, en_post = [], ""
    k = h.g.choice(["none", "with", "vehicle", "for"], [8, 2.5, 2, 1.5])
    if k == "with":
        refl = s.pron in ("i(me)", "we", "tm", "aap", "that") or True
        kw = h.g.pick("KIN")
        if getattr(s, "noun", None) is not None and s.noun.g == kw.g:
            raise Skip
        poss = POSS["self"][form3(kw.gen, False, True)]
        own = {"i(me)": "my", "we": "our", "tm": "your", "aap": "your"}.get(s.pron or "", None)
        if own is None:
            own = getattr(s, "poss_pron", None) or ("their" if s.pl else ("her" if s.gen == "f" else "his"))
        pre = [poss, kw.g, "of(ky)", "with"]
        en_post = f" with {own} {kw.en}"
        del refl
    elif k == "vehicle":
        if w.g in ("classroom", "washroom", "staffroom", "school-canteen", "ground(land)", "garden", "library"):
            raise Skip
        if c in ("COUNTRY",):
            v = h.g.choice([W("airplane", "plane", "m"), W("ship(boat)", "ship", "m")], [4, 1])
        else:
            v = h.g.pick("VEHICLE")
            if v.g in ("fighter-jet", "tractor", "ambulance", "ship(boat)", "donkey-cart", "airplane") and c != "CITY":
                raise Skip
            if v.g in ("fighter-jet", "tractor", "ambulance", "ship(boat)", "donkey-cart", "rickshaw") and c == "CITY":
                raise Skip
        pre = [v.g, "in"]
        en_post = f" by {v.en}"
    elif k == "for":
        pairs = {"hospital": [("medication", "medicine")], "library": [("book", "a book")], "bookshop": [("book", "a book"), ("notebook", "a notebook")],
                 "market": [("vegetables", "vegetables"), ("fruit", "fruit"), ("sweets", "sweets"), ("flour", "flour")],
                 "mosque": [("salat", "prayers")], "school": [("examination", "the exam"), ("meeting(noun)", "a meeting")],
                 "office": [("work", "work"), ("meeting(noun)", "a meeting")], "garden": [("stroll", "a walk")],
                 "ground(land)": [("workout", "exercise"), ("sports", "sports")], "saudi-arabia": [("hajj", "Hajj")],
                 "shop": [("milk", "milk"), ("egg", "eggs"), ("bread", "bread"), ("sugar", "sugar")],
                 "bank(institution)": [("loan", "a loan"), ("work", "some work")], "post-office": [("work", "some work")],
                 "city": [("work", "work"), ("duty", "a job")], "village": [("wedding", "a wedding")],
                 "murree": [("stroll", "a trip")], "school-canteen": [("tea", "tea"), ("samosa", "samosas")],
                 "hotel": [("tea", "tea")], "restaurant": [("feast", "a dinner party")], "college": [("examination", "the exam")],
                 "university": [("examination", "the exam")], "stadium": [("competition", "the match")]}
        if w.g not in pairs:
            raise Skip
        p = h.g.choice(pairs[w.g])
        pre = [p[0], "of(ky)", "liy(for)"]
        en_post = f" for {p[1]}"
    return w, c, pre, en_post


@T("go.future", 9)
def t_go_fut(h: H):
    s = h.subject()
    w, c, pre, en_post = go_bits(h, s)
    t, t_en = h.time_fut() if h.g.chance(0.6) else ([], "")
    core = pre + [w.g]
    to = h.to_place_en(w, c) + en_post
    v = h.g.choice(["plain", "neg", "q", "when", "sugg"], [7, 2.5, 2.5, 1.5, 1.5])
    if v == "plain":
        return h.order(t, s.direct) + core + [s.subj_form("go"), s.fut()], S_(h.add_time(f"{s.en} will go {to}", t_en)), "statement"
    if v == "neg":
        return h.order(t, s.direct) + core + ["not", s.subj_form("go"), s.fut()], S_(h.add_time(f"{s.en} will not go {to}", t_en)), "negative"
    if v == "q":
        return ["what"] + s.direct + t + core + [s.subj_form("go"), s.fut()], Q_(h.add_time(f"will {s.en} go {to}", t_en)), "question"
    if v == "when":
        return s.direct + core + ["when", s.subj_form("go"), s.fut()], Q_(f"when will {s.en} go {to}"), "question"
    if s.pron != "we":
        raise Skip
    return t + ["we"] + core + ["jaein"], S_(h.add_time(f"let us go {to}", t_en)), "command"


@T("go.past", 8)
def t_go_past(h: H):
    s = h.subject()
    w, c, pre, en_post = go_bits(h, s)
    t, t_en = h.time_past() if h.g.chance(0.5) else ([], "")
    core = pre + [w.g]
    to = h.to_place_en(w, c) + en_post
    v = h.g.choice(["plain", "was", "neg", "q"], [6, 3, 2.5, 2.5])
    if v == "plain":
        return h.order(t, s.direct) + core + [s.went()], S_(h.add_time(f"{s.en} went {to}", t_en)), "statement"
    if v == "was":
        return h.order(t, s.direct) + core + [s.went(), s.was()], S_(h.add_time(f"{s.en} had gone {to}", t_en)), "statement"
    if v == "neg":
        return h.order(t, s.direct) + core + ["not", s.went()], S_(h.add_time(f"{s.en} did not go {to}", t_en)), "negative"
    return ["what"] + s.direct + t + core + [s.went()], Q_(h.add_time(f"did {s.en} go {to}", t_en)), "question"


@T("go.command", 5)
def t_go_imp(h: H):
    s = h.pron("tm aap")
    w, c, pre, en_post = go_bits(h, s)
    core = pre + [w.g]
    to = h.to_place_en(w, c) + en_post
    verb = "jao" if s.p == "2t" else "jaein"
    t, t_en = h.g.choice([([], ""), (["ab"], " now"), (["right-now"], " right now"), (["tomorrow"], " tomorrow"),
                          (["hurry"], " quickly")], [6, 2, 1, 2, 2])
    subj = s.direct if h.g.chance(0.6) else []
    v = h.g.choice(["plain", "neg"], [5, 2])
    if v == "plain":
        return subj + t + core + [verb], S_(f"go {to}{t_en}"), "command"
    if t == ["hurry"]:
        raise Skip
    return subj + t + core + ["not", verb], S_(f"do not go {to}{t_en}"), "command"


@T("go.who", 2)
def t_go_who(h: H):
    w, c = h.place()
    to = h.to_place_en(w, c)
    v = h.g.choice(["who_fut", "who_past", "with_whom"], [3, 3, 2])
    if v == "who_fut":
        t, t_en = h.time_fut() if h.g.chance(0.5) else ([], "")
        return t + ["who", w.g, "jaey", "ga(will)"], Q_(h.add_time(f"who will go {to}", t_en)), "question"
    if v == "who_past":
        return ["who", w.g, "gia"], Q_(f"who went {to}"), "question"
    s = h.pron("tm aap he she they")
    return s.direct + ["whom", "of(ky)", "with", w.g, s.subj_form("go"), s.fut()], Q_(f"who will {s.en} go {to} with"), "question"


@T("come.future", 5)
def t_come_fut(h: H):
    s = h.subject()
    t, t_en = h.time_fut() if h.g.chance(0.6) else ([], "")
    o = h.g.choice(["none", "here", "place", "my", "from"], [3, 3, 4, 3, 3])
    core, en = [], "come"
    if o == "here":
        core, en = ["here"], "come here"
    elif o == "place":
        w = h.g.pick("PLACE")
        core, en = [w.g], f"come {h.to_place_en(w, 'PLACE')}"
    elif o == "my":
        ow = h.pron("i we")
        if s.pron in ("i(me)", "we"):
            raise Skip
        hw = W("house", "house", "m")
        core, en = ow.of(hw, True) + ["house"], f"come to {ow.en_poss} house"
    elif o == "from":
        w = h.g.pick(h.g.choice(["CITY", "COUNTRY", "PLACE"], [4, 2, 3]))
        core = [w.g, "from"]
        en = f"come back from {w.en if w.bare else w.the()}" if w.g != "house" else "come from home"
    v = h.g.choice(["plain", "neg", "q", "when"], [6, 2.5, 2.5, 2.5])
    if o == "none" and not t and v == "plain":
        raise Skip     # bare "subject + come" is the shape of several real test sentences: not written
    if v == "plain":
        return h.order(t, s.direct) + core + [s.subj_form("come"), s.fut()], S_(h.add_time(f"{s.en} will {en}", t_en)), "statement"
    if v == "neg":
        return h.order(t, s.direct) + core + ["not", s.subj_form("come"), s.fut()], S_(h.add_time(f"{s.en} will not {en}", t_en)), "negative"
    if v == "q":
        return ["what"] + s.direct + t + core + [s.subj_form("come"), s.fut()], Q_(h.add_time(f"will {s.en} {en}", t_en)), "question"
    return s.direct + core + ["when", s.subj_form("come"), s.fut()], Q_(f"when will {s.en} {en}"), "question"


@T("come.past", 5)
def t_come_past(h: H):
    s = h.subject()
    t, t_en = h.time_past() if h.g.chance(0.5) else ([], "")
    o = h.g.choice(["from", "place", "my", "veh"], [5, 4, 2, 2])
    if o == "from":
        w = h.g.pick(h.g.choice(["CITY", "COUNTRY", "PLACE"], [4, 2, 4]))
        core = [w.g, "from"]
        en = f"came from {w.en if w.bare else w.the()}" if w.g != "house" else "came from home"
        en_neg = en.replace("came", "come", 1)
    elif o == "place":
        w = h.g.pick("PLACE")
        core, en = [w.g], f"came {h.to_place_en(w, 'PLACE')}"
        en_neg = en.replace("came", "come", 1)
    elif o == "my":
        ow = h.pron("i we")
        if s.pron in ("i(me)", "we"):
            raise Skip
        hw = W("house", "house", "m")
        core, en = ow.of(hw, True) + ["house"], f"came to {ow.en_poss} house"
        en_neg = en.replace("came", "come", 1)
    else:
        v_ = h.g.choice([W("bus", "bus", "f"), W("car", "car", "f"), W("train(vehicle)", "train", "f"),
                         W("rickshaw", "rickshaw", "m"), W("van", "van", "f"), W("motorcycle", "motorcycle", "f")])
        core, en = [v_.g, "in"], f"came by {v_.en}"
        en_neg = en.replace("came", "come", 1)
    v = h.g.choice(["plain", "neg", "q", "was"], [6, 2.5, 2.5, 2])
    if v == "plain":
        return h.order(t, s.direct) + core + [s.came()], S_(h.add_time(f"{s.en} {en}", t_en)), "statement"
    if v == "was":
        return h.order(t, s.direct) + core + [s.came(), s.was()], S_(h.add_time(f"{s.en} had {en.replace('came', 'come', 1)}", t_en)), "statement"
    if v == "neg":
        return h.order(t, s.direct) + core + ["not", s.came()], S_(h.add_time(f"{s.en} did not {en_neg}", t_en)), "negative"
    return ["what"] + s.direct + t + core + [s.came()], Q_(h.add_time(f"did {s.en} {en_neg}", t_en)), "question"


@T("come.command", 4)
def t_come_imp(h: H):
    s = h.pron("tm aap")
    verb = "aao" if s.p == "2t" else "aaein"
    o = h.g.choice(["with_me", "place", "my_house", "time", "inside"], [4, 4, 3, 3, 2])
    subj = s.direct if h.g.chance(0.5) else []
    if o == "with_me":
        ow = h.pron("i we")
        w = h.g.pick("PLACE") if h.g.chance(0.5) else None
        if w is None:
            return subj + ow.with_() + [verb], S_(f"come with {ow.en_obj}"), "command"
        return subj + ow.with_() + [w.g, verb], S_(f"come {h.to_place_en(w, 'PLACE')} with {ow.en_obj}"), "command"
    if o == "place":
        w = h.g.pick("PLACE")
        t = h.g.choice([([], ""), (["tomorrow"], " tomorrow"), (["hurry"], " quickly"), (["ab"], " now")], [5, 3, 2, 1])
        if h.g.chance(0.2) and t[0] != ["hurry"]:
            return subj + t[0] + [w.g, "not", verb], S_(f"do not come {h.to_place_en(w, 'PLACE')}{t[1]}"), "command"
        return subj + t[0] + [w.g, verb], S_(f"come {h.to_place_en(w, 'PLACE')}{t[1]}"), "command"
    if o == "my_house":
        ow = h.pron("i we")
        hw = W("house", "house", "m")
        t = h.g.choice([([], ""), (["tomorrow"], " tomorrow"), (["evening", "to"], " in the evening")], [4, 3, 2])
        return subj + t[0] + ow.of(hw, True) + ["house", verb], S_(f"come to {ow.en_poss} house{t[1]}"), "command"
    if o == "time":
        t = h.g.choice([(["tomorrow"], "tomorrow"), (["evening", "to"], "in the evening"), (["morning"], "in the morning"),
                        (["hurry"], "quickly"), (["again"], "again"), (["time", "at"], "on time")])
        if not subj:
            subj = s.direct
        if h.g.chance(0.25) and t[0] != ["hurry"] and t[0] != ["time", "at"] and t[0] != ["again"]:
            return subj + t[0] + ["not", verb], S_(f"do not come {t[1]}"), "command"
        return subj + t[0] + [verb], S_(f"come {t[1]}"), "command"
    w = h.g.choice([("classroom", "into the classroom"), ("house", "into the house"), ("office", "into the office"),
                    ("shop", "into the shop"), ("garden", "into the garden")])
    return subj + [w[0], "in", verb], S_(f"come {w[1]}"), "command"


@T("come.vehicle", 3)
def t_vehicle_came(h: H):
    v = h.g.pick("VEHICLE")
    if v.g in ("fighter-jet", "tractor", "donkey-cart", "motorcycle", "car"):
        raise Skip
    f = v.gen == "f"
    k = h.g.choice(["came", "went", "when", "will", "late", "neg"], [4, 3, 3, 3, 0, 2])
    if k == "came":
        return [v.g, "aaei(came)" if f else "aaia(came)"], S_(f"the {v.en} has come"), "statement"
    if k == "went":
        return [v.g, "gei" if f else "gia"], S_(f"the {v.en} has left"), "statement"
    if k == "when":
        return [v.g, "when", "aaey", "gi" if f else "ga(will)"], Q_(f"when will the {v.en} come"), "question"
    if k == "will":
        t = h.g.choice([(["ab"], "now"), (["right-now"], "right now"), (["evening", "to"], "in the evening"),
                        (["tomorrow"], "tomorrow"), (["half-an-hour", "in"], "in half an hour"),
                        (["10", "minute(unit-of-time)", "in"], "in ten minutes"), (["5", "minute(unit-of-time)", "in"], "in five minutes")])
        return [v.g] + t[0] + ["aaey", "gi" if f else "ga(will)"], S_(f"the {v.en} will come {t[1]}"), "statement"
    return [v.g, "not", "aaei(came)" if f else "aaia(came)"], S_(f"the {v.en} did not come"), "negative"


# ================================================================================================ see
@T("see.all", 8)
def t_see(h: H):
    s = h.subject()
    w = h.g.pick("WATCH") if h.g.chance(0.6) else h.g.pick(h.g.choice(["ANIMAL", "LANDMARK", "VEHICLE"], [4, 2, 1]))
    obj_en = w.en if (w.bare and not w.pl and w.en[:1].isupper()) else (w.the() if (w.bare or w.g in (
        "moon", "sky", "sun", "sea", "zoo", "museum", "exhibition", "procession", "competition", "rainbow")) else w.a())
    watch = w.g in ("movie", "drama", "cartoon", "tv", "program", "competition", "spectacle", "procession")
    vb = "watch" if watch else "see"
    loc, loc_en = [], ""
    if w.g in ANIMALS and h.g.chance(0.6):
        wild = w.g in ("lion", "elephant", "giraffe", "crocodile", "monkey", "camel", "peacock", "tortoise", "owl")
        loc, loc_en = h.g.choice([(["zoo", "in"], " at the zoo"), (["jungle", "in"], " in the forest"),
                                  (["village", "in"], " in the village"), (["garden", "in"], " in the garden")],
                                 [5, 2, 0 if wild else 2, 0 if wild else 1])
    elif w.g in ("moon", "stars", "rainbow", "sun") and h.g.chance(0.5):
        loc, loc_en = ["sky", "in"], " in the sky"
    elif w.g in _glosses("LANDMARK") and h.g.chance(0.5):
        loc, loc_en = [LANDMARK_CITY[w.g], "in"], " in " + LANDMARK_CITY[w.g].capitalize()
    v = h.g.choice(["fut", "fut_neg", "fut_q", "past", "past_neg", "past_q", "imp", "sugg"], [5, 2, 2, 6, 2, 2.5, 4, 1.5])
    if v.startswith("fut"):
        t, t_en = h.time_fut() if h.g.chance(0.5) else ([], "")
        if v == "fut":
            return h.order(t, s.direct) + loc + [w.g, s.subj_form("see"), s.fut()], S_(h.add_time(f"{s.en} will {vb} {obj_en}{loc_en}", t_en)), "statement"
        if v == "fut_neg":
            return h.order(t, s.direct) + loc + [w.g, "not", s.subj_form("see"), s.fut()], S_(h.add_time(f"{s.en} will not {vb} {obj_en}{loc_en}", t_en)), "negative"
        return ["what"] + s.direct + t + loc + [w.g, s.subj_form("see"), s.fut()], Q_(h.add_time(f"will {s.en} {vb} {obj_en}{loc_en}", t_en)), "question"
    if v.startswith("past"):
        saw = "dekhi" if w.gen == "f" else ("dekhy" if w.pl else "dikha")
        t, t_en = h.time_past() if h.g.chance(0.4) else ([], "")
        past_en = "watched" if watch else "saw"
        if v == "past":
            return h.order(t, s.erg()) + loc + [w.g, saw], S_(h.add_time(f"{s.en} {past_en} {obj_en}{loc_en}", t_en)), "statement"
        if v == "past_neg":
            return h.order(t, s.erg()) + loc + [w.g, "not", saw], S_(h.add_time(f"{s.en} did not {vb} {obj_en}{loc_en}", t_en)), "negative"
        return ["what"] + s.erg() + t + loc + [w.g, saw], Q_(h.add_time(f"did {s.en} {vb} {obj_en}{loc_en}", t_en)), "question"
    if v == "imp":
        p = h.pron("tm aap")
        verb = "dekho" if p.p == "2t" else "dekhein"
        d = h.g.choice([("that", "that"), ("it", "this")])
        if w.bare and not w.pl:
            return (p.direct if h.g.chance(0.4) else []) + loc + [w.g, verb], S_(f"look at {obj_en}{loc_en}"), "command"
        dd = ("those" if d[0] == "that" else "these") if w.pl else d[1]
        return (p.direct if h.g.chance(0.4) else []) + [d[0], w.g, verb], S_(f"look at {dd} {w.en}"), "command"
    if s.pron != "we":
        raise Skip
    return ["we"] + loc + [w.g, "dekhein"], S_(f"let us {vb} {obj_en}{loc_en}"), "command"


@T("see.dream", 1)
def t_dream(h: H):
    s = h.subject()
    v = h.g.choice(["good", "bad", "plain"], [3, 2, 3])
    a = {"good": ["1", "good"], "bad": ["1", "fearsome"], "plain": ["1"]}[v]
    e = {"good": "a good dream", "bad": "a scary dream", "plain": "a dream"}[v]
    t = h.g.choice([([], ""), (["night", "to"], " at night")])
    return s.erg() + t[0] + a + ["dream", "dikha"], S_(f"{s.en} had {e}{t[1]}"), "statement"


# ================================================================================================ do (karna)
# noun gloss, English verb, where it fits: "good" (said as advice), "bad" (said as "do not ..."), "plain"
DO_NOUNS = [
    ("work", "work", "good", 8), ("hard-work", "work hard", "good", 5), ("workout", "exercise", "good", 5),
    ("stroll", "go for a walk", "good", 4), ("relax", "rest", "good", 4), ("try", "try", "good", 4),
    ("focus", "pay attention", "good", 3), ("hurry", "hurry", "imp", 2), ("wait", "wait", "good", 3),
    ("reconcile", "make peace", "good", 1), ("help", "help", "good", 2), ("duty", "do a job", "plain", 2),
    ("conversation", "talk", "plain", 4), ("promise", "make a promise", "plain", 1), ("preach", "preach", "plain", 1),
    ("complaint", "complain", "bad", 2), ("noise", "make noise", "bad", 5), ("sin", "sin", "bad", 1),
    ("fraud", "cheat people", "bad", 1), ("duplicate", "copy", "bad", 3), ("backbiting", "backbite", "bad", 1),
    ("cruelty", "be cruel", "badimp", 1), ("stubbornness", "be stubborn", "badimp", 1.5), ("anger", "get angry", "bad", 2),
    ("worry", "worry", "bad", 3), ("greed", "be greedy", "badimp", 1), ("arrogance", "be arrogant", "badimp", 1),
    ("extravagant", "waste money", "bad", 1), ("fun", "have fun", "plain", 2), ("irrigation", "water the fields", "farmer", 1),
    ("rebellion", "rebel", "badimp", 0.5), ("untruth", "tell lies", "none", 0), ("selfishness", "be selfish", "badimp", 0.5),
    ("happy-talk", "speak kindly", "good", 0.5), ("act-upon", "act on it", "none", 0), ("obedience", "obey", "good", 0.7),
    ("respect", "show respect", "good", 0.5), ("celebration", "celebrate", "plain", 1),
]
# transitive: noun gloss, postposition after the object (None = no postposition), English verb + preposition
DO_TRANS = [
    ("help", "of(ki)", "help", "PERSON_OBJ", 6), ("wait", "ka", "wait for", "WAIT", 5), ("search", "of(ki)", "look for", "SEARCH", 5),
    ("respect", "of(ki)", "respect", "RESPECT", 4), ("use", "ka", "use", "USE", 6), ("start", None, "start", "START", 3),
    ("complete", None, "finish", "FINISH", 3), ("shut", None, "close", "SHUT", 3), ("forgive", "to", "forgive", "PERSON_OBJ", 2),
    ("ignore", "to", "ignore", "PERSON_OBJ", 1.5), ("welcome(reception)", "ka", "welcome", "PERSON_OBJ", 1.5),
    ("obedience", "of(ki)", "obey", "OBEY", 1.5), ("transform", None, "change", "CHANGE", 1.5),
    ("decorated", "of(ki)", "decorate", "DECOR", 1), ("admire", None, "like", "LIKE", 0), ("include", "to", "include", "PERSON_OBJ", 0.7),
    ("complaint", "of(ki)", "complain about", "PERSON_OBJ", 1), ("duplicate", "of(ki)", "copy", "COPY", 1),
    ("advertisement", "of(ki)", "advertise", "ADVERT", 0.5), ("collection", None, "collect", "COLLECT", 0),
]
OBJ_SETS = {
    "WAIT": [("bus", "the bus", "f"), ("train(vehicle)", "the train", "f"), ("result", "the result", "m"), ("holiday", "the holidays", "f"),
             ("rain", "the rain", "f"), ("van", "the van", "f"), ("rickshaw", "a rickshaw", "m"), ("doctor(physician)", "the doctor", "m"),
             ("teacher", "the teacher", "m"), ("ambulance", "the ambulance", "f"), ("break(pause)", "the break", "m"),
             ("evening", "the evening", "f"), ("sunday", "Sunday", "m"), ("spring(season)", "spring", "f"), ("time", "the right time", "m")],
    "SEARCH": [("pen", "the pen", "m"), ("book", "the book", "f"), ("bag(noun)", "the bag", "m"), ("duty", "a job", "f"), ("house", "a house", "m"),
               ("thief", "the thief", "m"), ("notebook", "the notebook", "f"), ("eraser", "the eraser", "m"), ("pencil", "the pencil", "f"),
               ("identity-card", "the identity card", "m"), ("cat", "the cat", "f"), ("dog", "the dog", "m"), ("camera", "the camera", "m"),
               ("slippers", "the shoes", "m"), ("doctor(physician)", "a doctor", "m"), ("shop", "a shop", "f"), ("place", "a place", "f"),
               ("sharpener", "the sharpener", "m"), ("calculator", "the calculator", "m"), ("true", "the truth", "m")],
    "RESPECT": [("teacher", "the teacher", "m"), ("old-man", "old people", "m"),
                ("law", "the law", "m"), ("principal", "the principal", "m"), ("neighbors", "the neighbours", "m"),
                ("imam", "the imam", "m"), ("doctor(physician)", "the doctor", "m"), ("woman", "women", "f")],
    "USE": [("calculator", "a calculator", "m"), ("pen", "a pen", "m"), ("pencil", "a pencil", "f"), ("camera", "the camera", "m"),
            ("car", "the car", "f"), ("bus", "the bus", "f"), ("tools", "the tools", "m"), ("ink", "ink", "f"), ("medication", "the medicine", "f"),
            ("time", "time well", "m"), ("meter-rod", "a ruler", "m"), ("eraser", "an eraser", "m"), ("sharpener", "a sharpener", "m"),
            ("notebook", "a notebook", "f"), ("ballpoint", "a ballpoint pen", "m"), ("stapler", "the stapler", "m"), ("washroom", "the washroom", "m"),
            ("library", "the library", "f"), ("bottle(noun)", "a bottle", "f"), ("salt", "salt", "m"), ("sugar", "sugar", "f"),
            ("motorcycle", "the motorcycle", "f"), ("alarm(clock)", "an alarm clock", "m"), ("calendar", "a calendar", "m"),
            ("coal", "coal", "m"), ("word", "this word", "m"), ("urdu", "Urdu", "f"), ("english(language)", "English", "f")],
    "START": [("work", "the work", "m"), ("workout", "the exercise", "f"), ("program", "the programme", "m"), ("meeting(noun)", "the meeting", "f"),
              ("story", "the story", "f"), ("competition", "the competition", "m"), ("examination", "the exam", "m"),
              ("conversation", "the conversation", "f"), ("search", "the search", "f"), ("salat", "the prayer", "f"),
              ("drama", "the play", "m"), ("celebration", "the celebration", "m")],
    "FINISH": [("work", "the work", "m"), ("workout", "the exercise", "f"), ("story", "the story", "f"), ("search", "the search", "f"),
               ("salat", "the prayer", "f"), ("conversation", "the conversation", "f")],
    "OBEY": [("teacher", "the teacher", "m"), ("law", "the law", "m"), ("principal", "the principal", "m"),
             ("doctor(physician)", "the doctor", "m"), ("mother", "mother", "f"), ("papa", "father", "m"), ("allah", "Allah", "m"),
             ("paternal-grandfather", "grandfather", "m"), ("paternal-grandmother", "grandmother", "f")],
    "SHUT": [("tv", "the TV", "m"), ("shop", "the shop", "f"), ("bottle(noun)", "the bottle", "f"), ("book", "the book", "f"),
             ("bag(noun)", "the bag", "m"), ("closet", "the cupboard", "f"), ("notebook", "the notebook", "f"), ("diary", "the diary", "f"),
             ("alarm(clock)", "the alarm", "m"), ("camera", "the camera", "m"), ("gate(noun)", "the gate", "m")],
    "CHANGE": [("timetable", "the timetable", "m"), ("uniform(costume)", "the uniform", "m"), ("place", "the place", "f"), ("shirt", "the shirt", "f"),
               ("habit", "this habit", "f"), ("date(calendar)", "the date", "f"), ("name", "the name", "m"), ("system", "the system", "m"),
               ("law", "the law", "m"), ("address(noun)", "the address", "m")],
    "DECOR": [("house", "the house", "m"), ("classroom", "the classroom", "m"), ("school", "the school", "m"), ("car", "the car", "f"),
              ("shop", "the shop", "f"), ("garden", "the garden", "m"), ("streets", "the street", "f"), ("mosque", "the mosque", "f")],
    "COPY": [("notebook", "the notebook", "f"), ("book", "the book", "f"), ("word", "the words", "m"), ("story", "the story", "f")],
    "ADVERT": [("shop", "the shop", "f"), ("company(corporation)", "the company", "f"), ("factory", "the factory", "f"), ("school", "the school", "m"),
               ("exhibition", "the exhibition", "f"), ("movie", "the film", "f")],
    "COLLECT": [("photo", "pictures", "f"), ("book", "books", "f"), ("flower", "flowers", "m"), ("information", "information", "f"),
                ("tax", "taxes", "m"), ("zakat", "zakat", "f"), ("coal", "coal", "m"), ("tools", "tools", "m"), ("word", "words", "m")],
}


def do_place(h: H, noun: str):
    table = {"work": [("office", "at the office"), ("factory", "in the factory"), ("house", "at home"), ("shop", "in the shop"),
                      ("hospital", "in the hospital"), ("bank(institution)", "in the bank"), ("school", "at school"),
                      ("garden", "in the garden"), ("hotel", "in a hotel"), ("village", "in the village"), ("city", "in the city"),
                      ("market", "in the market"), ("company(corporation)", "in a company"), ("post-office", "at the post office")],
             "hard-work": [("school", "at school"), ("office", "at the office"), ("factory", "in the factory"), ("classroom", "in class")],
             "workout": [("ground(land)", "in the field"), ("garden", "in the garden"), ("house", "at home"), ("school", "at school")],
             "stroll": [("garden", "in the garden"), ("village", "in the village"), ("market", "in the market"), ("murree", "in Murree"),
                        ("zoo", "at the zoo"), ("city", "in the city"), ("jungle", "in the forest"), ("streets", "in the street")],
             "relax": [("house", "at home"), ("garden", "in the garden"), ("hostel", "in the hostel"), ("hotel", "in the hotel"),
                       ("staffroom", "in the staffroom")],
             "noise": [("classroom", "in class"), ("library", "in the library"), ("hospital", "in the hospital"), ("mosque", "in the mosque"),
                       ("house", "at home"), ("school", "at school"), ("streets", "in the street"), ("office", "in the office")],
             "conversation": [("classroom", "in class"), ("library", "in the library"), ("mosque", "in the mosque"), ("meeting(noun)", "in the meeting")],
             "wait": [("bus-stop", "at the bus stop"), ("railway-station", "at the railway station"), ("airport", "at the airport"),
                      ("here", "here"), ("there", "there"), ("gate(noun)", "at the door"), ("office", "at the office"), ("hospital", "at the hospital")],
             "duty": [("bank(institution)", "in a bank"), ("office", "in an office"), ("factory", "in a factory"), ("school", "in a school"),
                      ("hospital", "in a hospital"), ("hotel", "in a hotel"), ("dubai", "in Dubai"), ("lahore", "in Lahore"),
                      ("k(double-handed-letter)", "in Karachi"), ("islamabad", "in Islamabad"), ("company(corporation)", "in a company"),
                      ("saudi-arabia", "in Saudi Arabia")],
             "duplicate": [("examination", "in the exam"), ("classroom", "in class")],
             "fun": [("school", "at school"), ("wedding", "at the wedding"), ("village", "in the village"), ("garden", "in the garden"),
                     ("ground(land)", "in the field"), ("holiday", "in the holidays")],
             "preach": [("mosque", "in the mosque"), ("village", "in the village")],
             "irrigation": [("village", "in the village")]}
    if noun not in table or not h.g.chance(0.45):
        return [], ""
    p = h.g.choice(table[noun])
    if p[0] in ("here", "there"):
        return [p[0]], " " + p[1]
    return [p[0], "in" if p[0] not in ("gate(noun)", "bus-stop") else "at"], " " + p[1]


def do_frames(h: H, s_fixed: Subj | None, mid: list[str], noun: str, en: str, kind: str, extra_en: str = ""):
    """All Urdu constructions of "noun + karna". mid = signs before the noun (object, place)."""
    cons = ["hab", "hab_neg", "fut", "fut_neg", "imp", "imp_neg", "sugg", "q_hab", "q_fut", "when", "who", "keep"]
    wts = {"good": [6, 1, 4, 1, 6, 0, 2.5, 2, 1.5, 1, 1, 1.5], "plain": [6, 2, 4, 2, 3, 1.5, 1.5, 2, 1.5, 1, 1, 0.5],
           "bad": [2.5, 4, 0, 3, 0, 8, 0, 1.5, 0, 0, 2, 0], "badimp": [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
           "imp": [0, 0, 0, 0, 5, 0, 1, 0, 0, 0, 0, 0],
           "farmer": [6, 1, 3, 1, 0, 0, 0, 1, 1, 1, 0, 0], "trans": [6, 2, 4, 1.5, 5, 1.5, 1.5, 2, 1.5, 1, 1, 0]}[kind]
    if mid and kind == "good":       # with an object: no "keep ...ing", no "when do you ..."
        wts = wts[:9] + [0, wts[10], 0]
    c = h.g.choice(cons, wts)
    full_en = en + extra_en
    if kind == "bad" and c in ("hab", "q_hab") and s_fixed is None:
        s_fixed = h.subject(pron=0.4, kin=0.3, kinds="tm he she they")
    if c in ("imp", "imp_neg", "keep"):
        s = h.pron("tm aap")
        verb = "kro" if s.p == "2t" else "krein"
        subj = s.direct if h.g.chance(0.45) else []
        if c == "imp":
            pre, pre_en = h.g.choice([([], ""), (["again"], " again"), (["ab"], " now"), (["hurry"], " quickly"), (["always"], "always ")],
                                     [8, 1.5, 1.5, 1, 1.5])
            if (noun in ("hurry", "wait") and pre) or (mid and pre == ["hurry"]):
                pre, pre_en = [], ""
            if pre == ["always"]:
                return subj + pre + mid + [noun, verb], S_(f"always {full_en}"), "command"
            return subj + pre + mid + [noun, verb], S_(f"{full_en}{pre_en}"), "command"
        if c == "imp_neg":
            return subj + mid + [noun, "not", verb], S_(f"do not {full_en}"), "command"
        if s.p != "2t":
            raise Skip
        return subj + mid + [noun, "krty(do)", "rho(-ing-auxiliary-verb)"], S_(f"keep {ving(en)}{extra_en}"), "command"
    if c == "sugg":
        return ["we"] + mid + [noun, "krein"], S_(f"let us {full_en}"), "command"
    if c == "who":
        return ["who"] + mid + [noun, "does(krta)", "is"], Q_(f"who {v3(en)}{extra_en}"), "question"
    s = s_fixed or h.subject()
    if c in ("hab", "hab_neg", "q_hab"):
        t, t_en = h.time_hab() if h.g.chance(0.45) else ([], "")
        en_adv = "always " if t == ["always"] else ""
        if c == "hab":
            return h.order(t, s.direct) + mid + [noun, s.hab(), s.cop()], S_(h.add_time(f"{s.en} {en_adv}{s.pres(en)}{extra_en}", t_en)), "statement"
        if c == "hab_neg":
            return h.order(t, s.direct) + mid + [noun, "not", s.hab()], S_(h.add_time(f"{s.en} {s.do_en()} not {en_adv}{full_en}", t_en)), "negative"
        return ["what"] + s.direct + t + mid + [noun, s.hab(), s.cop()], Q_(h.add_time(f"{s.do_en()} {s.en} {en_adv}{full_en}", t_en)), "question"
    if c in ("fut", "fut_neg", "q_fut"):
        t, t_en = h.time_fut() if h.g.chance(0.5) else ([], "")
        if c == "fut":
            return h.order(t, s.direct) + mid + [noun, s.subj_form("do"), s.fut()], S_(h.add_time(f"{s.en} will {full_en}", t_en)), "statement"
        if c == "fut_neg":
            return h.order(t, s.direct) + mid + [noun, "not", s.subj_form("do"), s.fut()], S_(h.add_time(f"{s.en} will not {full_en}", t_en)), "negative"
        return ["what"] + s.direct + t + mid + [noun, s.subj_form("do"), s.fut()], Q_(h.add_time(f"will {s.en} {full_en}", t_en)), "question"
    # when
    if h.g.chance(0.5):
        return s.direct + mid + ["when", noun, s.hab(), s.cop()], Q_(f"when {s.do_en()} {s.en} {full_en}"), "question"
    return s.direct + mid + ["when", noun, s.subj_form("do"), s.fut()], Q_(f"when will {s.en} {full_en}"), "question"


@T("do.simple", 16)
def t_do_simple(h: H):
    n = h.g.choice(DO_NOUNS, [x[3] for x in DO_NOUNS])
    if n[2] == "none":
        raise Skip
    loc, loc_en = do_place(h, n[0])
    s = None
    if n[2] == "farmer":
        fw = W("farmer", "farmer", "m")
        s = noun_subj(fw)
    elif n[0] in ("duplicate", "noise") or loc and loc[0] in ("classroom", "examination", "school", "library", "ground(land)") and n[0] in (
            "conversation", "hard-work", "workout", "fun"):
        # things pupils do at school: the subject is a pupil or a pronoun
        k = h.g.choice(["pron", "boy", "girl", "student", "group"], [5, 2, 2, 2, 2])
        if k == "pron":
            s = h.pron()
        elif k == "group":
            s = h.group()
        else:
            s = noun_subj(W(k, k, "f" if k == "girl" else "m"), *h.g.choice([([], [], None), (["that"], ["that"], "that " + k)], [3, 1]))
    kind = n[2]
    if loc and n[0] in ("noise", "conversation", "duplicate"):
        kind = "bad"        # "talk in the library" is only written as something not to do
    return do_frames(h, s, loc, n[0], n[1], kind, loc_en)


def person_obj(h: H, s_hint: str = ""):
    """An object person in the "before a postposition" form + English."""
    k = h.g.choice(["kin", "person", "pron"], [5, 3, 2])
    if k == "kin":
        w = h.g.pick("KIN")
        o = h.owner("i tm we aap")
        return o.of(w, True) + [w.g], f"{o.en_poss} {w.en}", w
    if k == "person":
        w = h.g.pick("PERSON")
        if w.g in ("thief", "dacoit", "gangster", "spy", "enemy", "nawab", "chaudhary", "cheif", "founder"):
            raise Skip
        return [w.g], w.the(), w
    p = h.pron("he she they")
    return ["that"], p.en_obj, None


@T("do.object", 14)
def t_do_trans(h: H):
    n = h.g.choice(DO_TRANS, [x[4] for x in DO_TRANS])
    noun, post, en, oset = n[0], n[1], n[2], n[3]
    if oset == "PERSON_OBJ" or (oset == "RESPECT" and h.g.chance(0.5)):
        og, oen, _w = person_obj(h)
        if oset == "RESPECT" and (_w is None or _w.g in ("son", "daughter", "servant", "friend", "student", "boy", "girl", "beggar",
                                                          "patient(sick)", "brothers-son", "brothers-daughter", "sisters-son",
                                                          "sisters-daughter", "monitor(prefect)", "laborer")):
            raise Skip
    else:
        o = h.g.choice(OBJ_SETS[oset])
        og, oen = [o[0]], o[1]
    mid = og + ([post] if post else [])
    kind = "good" if noun in ("help", "respect", "obedience", "complete", "welcome(reception)", "forgive", "start") else "trans"
    return do_frames(h, None, mid, noun, f"{en} {oen}", kind)


@T("do.what", 3)
def t_do_what(h: H):
    s = h.subject(pron=0.6, kin=0.3)
    v = h.g.choice(["what_work", "what_fut", "what_hab", "work_where"], [4, 4, 2, 0])
    if v == "what_work":
        return s.direct + ["what", "work", s.hab(), s.cop()], Q_(f"what work {s.do_en()} {s.en} do"), "question"
    if v == "what_fut":
        t, t_en = h.time_fut()
        return s.direct + t + ["what", s.subj_form("do"), s.fut()], Q_(f"what will {s.en} do {t_en}"), "question"
    t, t_en = h.time_hab()
    if t == ["always"]:
        raise Skip
    return s.direct + t + ["what", s.hab(), s.cop()], Q_(f"what {s.do_en()} {s.en} do {t_en}"), "question"


# ================================================================================================ one-form verbs
STEM_VERBS = [
    # gloss, English, weight, optional place options
    ("play(sports)", "play", 8, [("ground(land)", "in", "in the field"), ("garden", "in", "in the garden"), ("school", "in", "at school"),
                                 ("streets", "in", "in the street"), ("house", "in", "at home"), ("stadium", "in", "in the stadium")]),
    ("walk", "walk", 4, [("road", "at", "on the road"), ("garden", "in", "in the garden"), ("streets", "in", "in the street"),
                         ("ground(land)", "in", "in the field")]),
    ("wake", "wake up", 2, []),
    ("wait", "wait", 0, []),
]


@T("stem.play_walk", 9)
def t_stem(h: H):
    vb = h.g.choice(STEM_VERBS, [x[2] for x in STEM_VERBS])
    g_, en = vb[0], vb[1]
    loc, loc_en = [], ""
    if vb[3] and h.g.chance(0.7):
        p = h.g.choice(vb[3])
        loc, loc_en = [p[0], p[1]], " " + p[2]
    comp, comp_en = [], ""
    s = h.subject()
    if g_ == "play(sports)" and h.g.chance(0.3):
        kw = h.g.choice([W("friend", "friend", "m"), W("brother", "brother", "m"), W("sister", "sister", "f"), W("cat", "cat", "f"),
                         W("dog", "dog", "m")])
        own = {"i(me)": "my", "we": "our", "tm": "your", "aap": "your"}.get(s.pron or "") or ("their" if s.pl else ("her" if s.gen == "f" else "his"))
        if getattr(s, "noun", None) is not None and s.noun.g == kw.g:
            raise Skip
        comp = [POSS["self"][form3(kw.gen, False, True)], kw.g, "of(ky)", "with"]
        comp_en = f" with {own} {kw.en}"
    c = h.g.choice(["prog", "prog_neg", "prog_q", "prog_past", "perf", "fut", "fut_neg", "imp", "imp_neg", "who"],
                   [7, 2, 2.5, 2.5, 2, 4, 1.5, 3, 1.5, 1])
    mid = comp + loc
    tail = comp_en + loc_en
    if g_ == "wake":
        mid, tail = [], ""
        if c in ("prog", "prog_neg", "prog_q", "prog_past", "who"):
            c = "perf"
    if c == "prog":
        t = h.g.choice([([], ""), (["ab"], " now"), (["right-now"], " right now")], [6, 1.5, 1.5])
        return s.direct + t[0] + mid + [g_, s.prog(), s.cop()], S_(f"{s.en} {s.be()} {ving(en)}{tail}{t[1]}"), "statement"
    if c == "prog_neg":
        return s.direct + mid + [g_, "not", s.prog()], S_(f"{s.en} {s.be()} not {ving(en)}{tail}"), "negative"
    if c == "prog_q":
        return ["what"] + s.direct + mid + [g_, s.prog(), s.cop()], Q_(f"{s.be()} {s.en} {ving(en)}{tail}"), "question"
    if c == "prog_past":
        return s.direct + mid + [g_, s.prog(), s.was()], S_(f"{s.en} {s.was_en()} {ving(en)}{tail}"), "statement"
    if c == "perf":
        pp = {"play": "played", "walk": "walked", "wake up": "woken up"}[en]
        return s.direct + mid + [g_, s.perf(), s.cop()], S_(f"{s.en} {s.have_en()} already {pp}{tail}"), "statement"
    if c in ("fut", "fut_neg"):
        t, t_en = h.time_fut() if h.g.chance(0.5) else ([], "")
        if g_ == "wake":
            t, t_en = h.g.choice([(["morning", "hurry"], "early in the morning"), (["tomorrow", "hurry"], "early tomorrow")])
        if c == "fut":
            return h.order(t, s.direct) + mid + [g_, s.fut()], S_(h.add_time(f"{s.en} will {en}{tail}", t_en)), "statement"
        return h.order(t, s.direct) + mid + ["not", g_, s.fut()], S_(h.add_time(f"{s.en} will not {en}{tail}", t_en)), "negative"
    if c == "who":
        return ["who"] + mid + [g_, "rha(-ing-auxiliary-verb)", "is"], Q_(f"who is {ving(en)}{tail}"), "question"
    p = h.pron("tm aap")
    subj = p.direct if h.g.chance(0.6) else []
    if comp:
        tail = f" with your {comp[1] if comp[1] != 'friend' else 'friend'}".replace("with your cat", "with your cat") + loc_en
        tail = " with your " + kw.en + loc_en
    if g_ == "wake":
        pre = h.g.choice([(["morning", "hurry"], " early in the morning"), (["hurry"], " quickly"), (["ab"], " now")])
        if c == "imp_neg":
            raise Skip
        return subj + pre[0] + [g_], S_(f"wake up{pre[1]}"), "command"
    if not mid:
        raise Skip
    if c == "imp":
        return subj + mid + [g_], S_(f"{en}{tail}"), "command"
    return subj + mid + ["not", g_], S_(f"do not {en}{tail}"), "command"


@T("stem.being_built", 2)
def t_built(h: H):
    w = h.g.choice([W("house", "house", "m"), W("road", "road", "f"), W("mosque", "mosque", "f"), W("school", "school", "m"),
                    W("hospital", "hospital", "m"), W("factory", "factory", "f"), W("canal", "canal", "f"), W("stadium", "stadium", "m"),
                    W("hotel", "hotel", "m"), W("shop", "shop", "f"), W("library", "library", "f"), W("airport", "airport", "m"),
                    W("university", "university", "f"), W("college", "college", "m"), W("bank(institution)", "bank", "m")])
    loc = h.g.choice([([], ""), (["here"], " here"), (["village", "in"], " in the village"), (["city", "in"], " in the city"),
                      (["hmary", "village", "in"], " in our village"), (["hmary", "city", "in"], " in our city")])
    prog = "rhi(-ing-auxiliary-verb)" if w.gen == "f" else "rha(-ing-auxiliary-verb)"
    perf = "has(chuki)" if w.gen == "f" else "has(chuka)"
    fut = "gi" if w.gen == "f" else "ga(will)"
    k = h.g.choice(["prog", "perf", "fut", "neg"], [5, 2, 3, 1])
    art = a_an("new " + w.en)
    if k == "prog":
        return loc[0] + ["1", "new", w.g, "make", prog, "is"], S_(f"{art} is being built{loc[1]}"), "statement"
    if k == "perf":
        return loc[0] + ["new", w.g, "make", perf, "is"], S_(f"the new {w.en} has been built{loc[1]}"), "statement"
    if k == "fut":
        return loc[0] + ["1", "new", w.g, "make", fut], S_(f"{art} will be built{loc[1]}"), "statement"
    return loc[0] + [w.g, "not", "make", prog], S_(f"the {w.en} is not being built{loc[1]}"), "negative"


# ================================================================================================ give / find / snatch
def giveable(h: H):
    c = h.g.choice(["SCHOOL_THING", "THING", "FRUIT", "FOOD", "DRINK", "MISC"], [6, 3, 3, 4, 3, 4])
    if c == "MISC":
        w = h.g.choice([W("medication", "the medicine", "fM"), W("time", "some time", "mM"), W("loan", "a loan", "mM"),
                        W("suggestion", "some advice", "mM"), W("approval", "permission", "fM"), W("information", "the information", "fM"),
                        W("help", "help", "fM"), W("sweets", "sweets", "fM"), W("flower", "a flower", "mM"), W("address(noun)", "the address", "mM"),
                        W("result", "the result", "mM"), W("holiday", "a day off", "fM"), W("duty", "a job", "fM"), W("respect", "respect", "fM"),
                        W("vegetables", "the vegetables", "fM"), W("fruit", "some fruit", "mM")])
        return [w.g], w.en, w
    w = h.g.pick(c)
    if w.g in ("tree", "plants", "gate(noun)", "closet", "coal", "clay", "iron(metal)", "china-clay", "limestone", "chair", "desk", "bell",
               "story", "timetable"):
        raise Skip
    det = h.g.choice(["a", "this", "poss", "new"], [5, 2, 3, 1.5])
    if det == "this":
        d = h.g.choice([("it", "this"), ("that", "that")])
        dd = (("these" if d[0] == "it" else "those") if w.pl else d[1])
        return [d[0], w.g], f"{dd} {w.en}", w
    if det == "poss":
        o = h.owner("i tm we aap he she")
        return o.of(w) + [w.g], f"{o.en_poss} {w.en}", w
    if det == "new" and not w.bare and c in ("SCHOOL_THING", "THING"):
        return ["new", w.g], a_an("new " + w.en), w
    return [w.g], (w.a() if not w.bare else ("some " + w.en if not w.pl else w.en)), w


@T("give.all", 11)
def t_give(h: H):
    og, oen, w = giveable(h)
    c = h.g.choice(["imp", "imp_neg", "fut", "fut_neg", "past", "past_neg", "q_past", "q_fut", "prog", "who"],
                   [6, 1.5, 5, 1.5, 6, 1.5, 2, 1.5, 0, 1.5])
    if c in ("imp", "imp_neg"):
        r = h.subject(pron=0.45, kin=0.4, kinds="i we he she they")
        if r.pron == "i(me)" and (w.g == "apple" or og[0] in ("1",)):
            raise Skip     # stay clear of the real test sentence "me 1 apple give"
        p = h.pron("tm aap")
        subj = p.direct if h.g.chance(0.4) else []
        if c == "imp":
            return subj + r.dat() + og + ["give"], S_(f"give {r.en_obj} {oen}"), "command"
        return subj + r.dat() + og + ["not", "give"], S_(f"do not give {r.en_obj} {any_(oen)}"), "command"
    s = h.subject()
    r = h.subject(pron=0.5, kin=0.4)
    if r.en == s.en or (r.pron and s.pron and r.pron == s.pron and r.pron != "that") or \
            (s.pron in ("i(me)", "we") and r.pron in ("i(me)", "we")) or (s.pron in ("tm", "aap") and r.pron in ("tm", "aap")):
        raise Skip
    if c == "who":
        return ["who"] + r.dat() + og + ["give", "ga(will)"], Q_(f"who will give {r.en_obj} {oen}"), "question"
    if c in ("fut", "fut_neg", "q_fut"):
        t, t_en = h.time_fut() if h.g.chance(0.4) else ([], "")
        if c == "fut":
            return h.order(t, s.direct) + r.dat() + og + ["give", s.fut()], S_(h.add_time(f"{s.en} will give {r.en_obj} {oen}", t_en)), "statement"
        if c == "fut_neg":
            return h.order(t, s.direct) + r.dat() + og + ["not", "give", s.fut()], S_(h.add_time(f"{s.en} will not give {r.en_obj} {any_(oen)}", t_en)), "negative"
        h.noq(s)
        return ["what"] + s.direct + t + r.dat() + og + ["give", s.fut()], Q_(h.add_time(f"will {s.en} give {r.en_obj} {any_(oen)}", t_en)), "question"
    t, t_en = h.time_past() if h.g.chance(0.3) else ([], "")
    if c == "past":
        return h.order(t, s.erg()) + r.dat() + og + ["give"], S_(h.add_time(f"{s.en} gave {r.en_obj} {oen}", t_en)), "statement"
    if c == "past_neg":
        return h.order(t, s.erg()) + r.dat() + og + ["not", "give"], S_(h.add_time(f"{s.en} did not give {r.en_obj} {any_(oen)}", t_en)), "negative"
    h.noq(s)
    return ["what"] + s.erg() + t + r.dat() + og + ["give"], Q_(h.add_time(f"did {s.en} give {r.en_obj} {any_(oen)}", t_en)), "question"


@T("find.all", 5)
def t_find(h: H):
    o = h.g.choice(OBJ_SETS["SEARCH"])
    w = W(o[0], o[1], o[2])
    s = h.subject()
    refl = POSS["self"][form3(w.gen, False)]
    own = {"i(me)": "my", "we": "our", "tm": "your", "aap": "your"}.get(s.pron or "") or ("their" if s.pl else ("her" if s.gen == "f" else "his"))
    bare_en = o[1].split(" ", 1)[1] if " " in o[1] else o[1]
    personal = o[0] in ("pen", "book", "bag(noun)", "notebook", "eraser", "pencil", "identity-card", "cat", "dog", "camera", "slippers",
                        "sharpener", "calculator")
    if personal and h.g.chance(0.6):
        og, oen = [refl, o[0]], f"{own} {bare_en}"
    else:
        og, oen = [o[0]], o[1]
    c = h.g.choice(["prog", "prog_q", "past", "past_neg", "imp", "fut", "prog_past"], [6, 2, 5, 2.5, 4, 3, 2])
    if c == "prog":
        return s.direct + og + ["find", s.prog(), s.cop()], S_(f"{s.en} {s.be()} looking for {oen}"), "statement"
    if c == "prog_q":
        return ["what"] + s.direct + og + ["find", s.prog(), s.cop()], Q_(f"{s.be()} {s.en} looking for {oen}"), "question"
    if c == "prog_past":
        return s.direct + og + ["find", s.prog(), s.was()], S_(f"{s.en} {s.was_en()} looking for {oen}"), "statement"
    if c == "past":
        return s.erg() + og + ["find"], S_(f"{s.en} looked for {oen}"), "statement"
    if c == "past_neg":
        return s.erg() + og + ["not", "find"], S_(f"{s.en} did not look for {oen}"), "negative"
    if c == "fut":
        return s.direct + og + ["find", s.fut()], S_(f"{s.en} will look for {oen}"), "statement"
    p = h.pron("tm aap")
    ow = h.owner("i we he she") if personal else None
    if ow is not None:
        return (p.direct if h.g.chance(0.4) else []) + ow.of(w) + [o[0], "find"], S_(f"look for {ow.en_poss} {bare_en}"), "command"
    return (p.direct if h.g.chance(0.4) else []) + [o[0], "find"], S_(f"look for {o[1]}"), "command"


@T("snatch_beg.all", 3)
def t_snatch(h: H):
    v = h.g.choice(["snatch", "beg_money", "beg_person", "beg_allah", "punish", "catch"], [4, 2, 3, 1, 3, 0])
    if v == "snatch":
        th = h.g.choice([W("thief", "thief", "m"), W("dacoit", "robber", "m"), W("gangster", "gangster", "m"), W("monkey", "monkey", "m"),
                         W("boy", "boy", "m")], [5, 3, 2, 1, 1])
        o = h.g.choice([W("bag(noun)", "bag", "m"), W("camera", "camera", "m"), W("car", "car", "f"), W("motorcycle", "motorcycle", "f"),
                        W("gold", "gold", "mM"), W("identity-card", "identity card", "m"), W("book", "book", "f"), W("toffee", "toffee", "f"),
                        W("banana", "banana", "m")])
        if th.g == "monkey" and o.g not in ("banana", "toffee", "bag(noun)"):
            raise Skip
        vic = h.subject(pron=0.5, kin=0.4, kinds="i we he she")
        if vic.owner:
            og = [POSS[vic.owner][form3(o.gen, False)], o.g]
        else:
            og = vic.obl + [KA[form3(o.gen, False)], o.g]
        if h.g.chance(0.25):
            return ["what", th.g, "ny"] + og + ["snatch"], Q_(f"did the {th.en} snatch {vic.en_poss} {o.en}"), "question"
        return [th.g, "ny"] + og + ["snatch"], S_(f"the {th.en} snatched {vic.en_poss} {o.en}"), "statement"
    if v == "beg_money":
        k = h.g.choice(["prog", "past", "neg"], [4, 3, 2])
        pl = h.g.choice([(["mosque", "of(ky)", "next"], " in front of the mosque"), (["market", "in"], " in the market"), (["road", "at"], " on the road"),
                         (["bus-stop", "at"], " at the bus stop"), ([], "")])
        if k == "prog":
            return ["beggar"] + pl[0] + ["beg", "rha(-ing-auxiliary-verb)", "is"], S_(f"the beggar is begging{pl[1]}"), "statement"
        if k == "past":
            s = h.subject(pron=0.5, kin=0.4, kinds="i we he she they")
            return ["beggar", "ny"] + (["me"] if s.pron == "i(me)" else s.obl) + ["from", "roti", "beg"], S_(f"the beggar asked {s.en_obj} for bread"), "statement"
        return ["that", "beg", "not", "rha(-ing-auxiliary-verb)"], S_("he is not begging"), "negative"
    if v == "beg_person":
        s = h.subject()
        r = h.subject(pron=0.3, kin=0.6, kinds="he she")
        if r.en == s.en:
            raise Skip
        o = h.g.choice([("loan", "a loan"), ("help", "help"), ("approval", "permission"), ("suggestion", "advice"), ("time", "time"),
                        ("book", "a book"), ("pen", "a pen"), ("forgive", "forgiveness"), ("information", "information"), ("medication", "medicine")])
        frm = (["me"] if r.pron == "i(me)" else r.obl) + ["from"]
        k = h.g.choice(["past", "imp", "fut"], [5, 2, 3])
        if k == "past":
            return s.erg() + frm + [o[0], "beg"], S_(f"{s.en} asked {r.en_obj} for {o[1]}"), "statement"
        if k == "fut":
            return s.direct + frm + [o[0], "beg", s.fut()], S_(f"{s.en} will ask {r.en_obj} for {o[1]}"), "statement"
        return frm + [o[0], "beg"], S_(f"ask {r.en_obj} for {o[1]}"), "command"
    if v == "beg_allah":
        o = h.g.choice([("forgive", "forgiveness"), ("help", "help"), ("mercy", "mercy"), ("blessing", "blessings")])
        return ["allah", "from", o[0], "beg"], S_(f"ask Allah for {o[1]}"), "command"
    pun = h.g.choice([W("judge(noun)", "judge", "m"), W("teacher", "teacher", "m"), W("principal", "principal", "m"), W("police-officer", "policeman", "m"),
                      W("papa", "father", "m")])
    bad = h.g.choice([W("thief", "thief", "m"), W("dacoit", "robber", "m"), W("gangster", "gangster", "m"), W("spy", "spy", "m"),
                      W("boy", "boy", "m"), W("student", "student", "m")])
    if pun.g in ("teacher", "principal", "papa") and bad.g not in ("boy", "student"):
        raise Skip
    if pun.g in ("judge(noun)", "police-officer") and bad.g in ("boy", "student"):
        raise Skip
    k = h.g.choice(["past", "fut", "neg"], [5, 3, 2])
    if k == "past":
        return [pun.g, "ny", bad.g, "to", "punish", "give"], S_(f"the {pun.en} punished the {bad.en}"), "statement"
    if k == "fut":
        return [pun.g, bad.g, "to", "punish", "give", "ga(will)"], S_(f"the {pun.en} will punish the {bad.en}"), "statement"
    return [pun.g, "ny", bad.g, "to", "punish", "not", "give"], S_(f"the {pun.en} did not punish the {bad.en}"), "negative"


# ================================================================================================ ideas, school, faith
@T("idea.good_bad", 7)
def t_idea(h: H):
    good = h.g.chance(0.5)
    if good:
        w = h.g.pick("GOOD_THING")
        k = h.g.choice(["necessary", "very", "for_us", "good", "benefit", "q"], [5, 3, 3, 3, 2, 2])
        if k == "necessary":
            return [w.g, "necessary", "is"], S_(f"{w.en} is important"), "statement"
        if k == "very":
            return [w.g, "very", "necessary", "is"], S_(f"{w.en} is very important"), "statement"
        if k == "for_us":
            o = h.g.choice([(["hmary"], "us"), (["mery"], "me"), (["tmhary"], "you"), (["all", "of(ky)"], "everyone"),
                            (["student", "of(ky)"], "a student"), (["muslim", "of(ky)"], "a Muslim")], [4, 2, 2, 3, 2, 0])
            return o[0] + ["liy(for)", w.g, "necessary", "is"], S_(f"{w.en} is important for {o[1]}"), "statement"
        if k == "good":
            return [w.g, "1", "good", "habit", "is"] if w.g in ("punctuality", "hard-work", "workout", "respect", "obedience", "help", "true", "salat",
                                                                 "discipline", "focus") else [w.g, "good", "is"], \
                S_(f"{w.en} is a good habit" if w.g in ("punctuality", "hard-work", "workout", "respect", "obedience", "help", "true", "salat",
                                                         "discipline", "focus") else f"{w.en} is good"), "statement"
        if k == "benefit":
            return [w.g, "ka", "very", "benefit", "is"], S_(f"{w.en} is very useful"), "statement"
        return ["what", w.g, "necessary", "is"], Q_(f"is {w.en} important"), "question"
    w = h.g.pick("BAD_THING")
    k = h.g.choice(["not_good", "sin", "bad_habit", "damage", "wrong", "q"], [5, 2.5, 3, 2.5, 3, 1.5])
    if k == "not_good":
        return [w.g, "good", "not", "is"], S_(f"{w.en} is not good"), "negative"
    if k == "sin":
        if w.g not in ("untruth", "fraud", "bribery", "cruelty", "arrogance", "backbiting", "hate", "greed", "duplicate", "snatch", "extravagant"):
            raise Skip
        return [w.g, "sin", "is"], S_(f"{w.en} is a sin"), "statement"
    if k == "bad_habit":
        if w.g not in ("untruth", "fraud", "backbiting", "noise", "stubbornness", "anger", "extravagant", "duplicate", "greed", "arrogance",
                       "selfishness", "workshy", "excuse(justification)", "nonsense"):
            raise Skip
        return [w.g, "1", "spoiled", "habit", "is"], S_(f"{w.en} is a bad habit"), "statement"
    if k == "damage":
        return [w.g, "from", "damage", "is"], S_(f"{w.en} does harm"), "statement"
    if k == "wrong":
        return [w.g, "wrong", "is"], S_(f"{w.en} is wrong"), "statement"
    return ["what", w.g, "good", "is"], Q_(f"is {w.en} good"), "question"


@T("school.subject", 6)
def t_subject(h: H):
    sub = h.g.pick("SUBJECT")
    v = h.g.choice(["adj", "exam", "teacher", "book", "result", "class", "period"], [6, 4, 4, 3, 3, 0, 0])
    if v == "adj":
        a = h.g.pick("ADJ_SUBJ")
        k = h.g.choice(["plain", "very", "neg", "q", "for_me"], [5, 3, 2, 2, 3])
        if k == "plain":
            return [sub.g, a.g, "is"], S_(f"{sub.en} is {a.en}"), "statement"
        if k == "very":
            return [sub.g, "very", a.g, "is"], S_(f"{sub.en} is very {a.en}"), "statement"
        if k == "neg":
            return [sub.g, a.g, "not", "is"], S_(f"{sub.en} is not {a.en}"), "negative"
        if k == "q":
            return ["what", sub.g, a.g, "is"], Q_(f"is {sub.en} {a.en}"), "question"
        o = h.g.choice([(["mery"], "me"), (["hmary"], "us"), (["tmhary"], "you")])
        if a.g not in ("easy", "difficult", "necessary"):
            raise Skip
        return o[0] + ["liy(for)", sub.g, a.g, "is"], S_(f"{sub.en} is {a.en} for {o[1]}"), "statement"
    if v == "exam":
        t = h.g.choice([(["today"], "today"), (["tomorrow"], "tomorrow"), (["day-after-tomorrow"], "the day after tomorrow"), ("day", "")])
        if t[0] == "day":
            d = h.g.pick("DAY")
            return [d.g, "to", sub.g, "ka", "examination", "is"], S_(f"the {sub.en} exam is on {d.en}"), "statement"
        if h.g.chance(0.2):
            return [sub.g, "ka", "examination", "when", "is"], Q_(f"when is the {sub.en} exam"), "question"
        return t[0] + [sub.g, "ka", "examination", "is"], S_(f"the {sub.en} exam is {t[1]}"), "statement"
    if v == "teacher":
        a = h.g.choice([("good", "good"), ("very", "very good"), ("new", "new"), ("ill", "ill"), ("busy", "busy"), ("who", "")])
        if a[0] == "who":
            return [sub.g, "ka", "teacher", "who", "is"], Q_(f"who is the {sub.en} teacher"), "question"
        mid = ["very", "good"] if a[0] == "very" else [a[0]]
        t = ["today"] if a[0] in ("ill", "busy") and h.g.chance(0.5) else []
        return t + [sub.g, "ka", "teacher"] + mid + ["is"], S_(f"the {sub.en} teacher is {a[1]}{' today' if t else ''}"), "statement"
    if v == "book":
        o = h.owner("i tm we aap he she")
        bw = h.g.choice([W("book", "book", "f"), W("notebook", "notebook", "f")])
        loc = h.g.choice([(["bag(noun)", "in"], "in the bag"), (["house", "in"], "at home"), (["desk", "at"], "on the table"),
                          (["closet", "in"], "in the cupboard"), (["new"], "new"), (["spoiled"], "damaged")])
        return o.of(bw) + [sub.g, "of(ki)", bw.g] + loc[0] + ["is"], S_(f"{o.en_poss} {sub.en} {bw.en} is {loc[1]}"), "statement"
    o = h.owner("i tm we aap he she")
    a = h.g.choice([("good", "good"), ("spoiled", "bad"), ("very", "very good")])
    mid = ["very", "good"] if a[0] == "very" else [a[0]]
    k = h.g.choice(["was", "pass", "fail"], [4, 2, 1.5])
    if k == "was":
        res = W("result", "result", "m")
        return [sub.g, "in"] + o.of(res) + ["result"] + mid + ["tha"], S_(f"{o.en_poss} result in {sub.en} was {a[1]}"), "statement"
    s = h.subject(pron=0.5, kin=0.4)
    if getattr(s, "noun", None) is not None and s.noun.g not in YOUNG_KIN + ("boy", "girl", "student", "monitor(prefect)"):
        raise Skip
    if k == "pass":
        return s.direct + [sub.g, "in", "pass(succeed)", s.cop()], S_(f"{s.en} {'has' if s.cop() == 'is' else 'have'} passed in {sub.en}"), "statement"
    return s.direct + [sub.g, "in", "fail", s.cop()], S_(f"{s.en} {'has' if s.cop() == 'is' else 'have'} failed in {sub.en}"), "statement"


@T("school.misc", 4)
def t_school_misc(h: H):
    k = h.g.choice([
        (["it", "word", "wrong", "is"], "this word is wrong", "statement"), (["it", "word", "wrong", "not", "is"], "this word is not wrong", "negative"),
        (["it", "true", "is"], "this is true", "statement"), (["it", "true", "not", "is"], "this is not true", "negative"),
        (["it", "untruth", "is"], "this is a lie", "statement"), (["it", "nonsense", "is"], "this is nonsense", "statement"),
        (["it", "1", "rumor", "is"], "this is a rumour", "statement"), (["it", "1", "joke", "is"], "this is a joke", "statement"),
        (["it", "1", "joke", "tha"], "it was a joke", "statement"),
        (["it", "1", "good", "suggestion", "is"], "this is good advice", "statement"), (["it", "1", "excuse(justification)", "is"], "this is an excuse", "statement"),
        (["it", "work", "difficult", "is"], "this work is difficult", "statement"), (["it", "work", "easy", "is"], "this work is easy", "statement"),
        (["it", "work", "necessary", "is"], "this work is important", "statement"), (["it", "work", "complete", "is"], "this work is finished", "statement"),
        (["it", "work", "complete", "not", "is"], "this work is not finished", "negative"),
        (["it", "work", "unnecessary", "is"], "this work is pointless", "statement"),
        (["it", "story", "interesting", "is"], "this story is interesting", "statement"), (["it", "story", "true", "is"], "this story is true", "statement"),
        (["it", "word", "singular", "is"], "this word is singular", "statement"), (["it", "word", "plural", "is"], "this word is plural", "statement"),
        (["it", "word", "masculine", "is"], "this word is masculine", "statement"), (["it", "word", "feminine", "is"], "this word is feminine", "statement"),
        (["it", "word", "ka", "antonym", "what", "is"], "what is the opposite of this word", "question"),
        (["it", "word", "ka", "plural", "what", "is"], "what is the plural of this word", "question"),
        (["what", "it", "word", "plural", "is"], "is this word plural", "question"),
        (["examination", "very", "difficult", "tha"], "the exam was very difficult", "statement"), (["examination", "easy", "tha"], "the exam was easy", "statement"),
        (["examination", "near", "are"], "the exams are near", "statement"), (["result", "tomorrow", "aaey", "ga(will)"], "the result will come tomorrow", "statement"),
        (["result", "when", "aaey", "ga(will)"], "when will the result come", "question"), (["result", "aaia(came)"], "the result has come", "statement"),
        (["break(pause)", "ka", "time", "is"], "it is break time", "statement"), (["holiday", "ka", "time", "is"], "it is home time", "statement"),
        (["assembly(congregation)", "ka", "time", "is"], "it is time for assembly", "statement"),
        (["bell", "ka", "wait", "kro"], "wait for the bell", "command"), (["classroom", "in", "discipline", "necessary", "is"], "discipline is important in class", "statement"),
        (["school", "in", "uniform(costume)", "necessary", "is"], "a uniform is required at school", "statement"),
        (["time", "of(ki)", "punctuality", "necessary", "is"], "being on time is important", "statement"),
        (["we", "all", "student", "are"], "we are all students", "statement"), (["we", "all", "friend", "are"], "we are all friends", "statement"),
        (["all", "student", "classroom", "in", "are"], "all the students are in the classroom", "statement"),
        (["all", "student", "ground(land)", "in", "are"], "all the students are in the field", "statement"),
        (["few", "student", "library", "in", "are"], "some students are in the library", "statement"),
        (["today", "all", "student", "pass(succeed)", "are"], "all the students have passed today", "statement"),
        (["teacher", "staffroom", "in", "is"], "the teacher is in the staffroom", "statement"), (["principal", "office", "in", "is"], "the principal is in the office", "statement"),
        (["monitor(prefect)", "who", "is"], "who is the class monitor", "question"), (["today", "teacher", "not", "aaia(came)"], "the teacher did not come today", "negative"),
        (["today", "all", "student", "aaey"], "all the students came today", "statement"), (["today", "few", "student", "aaey"], "few students came today", "statement"),
        (["first", "apna(zati)", "name", "dekho"], "first look at your name", "command"), (["first", "it", "word", "dekho"], "first look at this word", "command"),
        (["it", "photo", "focus", "from", "dekho"], "look at this picture carefully", "command"), (["timetable", "dekho"], "look at the timetable", "command"),
        (["calendar", "dekho"], "look at the calendar", "command"), (["apni", "notebook", "dekho"], "look at your notebook", "command"),
        (["apni", "book", "shut", "kro"], "close your book", "command"), (["apna(zati)", "bag(noun)", "shut", "kro"], "close your bag", "command"),
        (["apni", "apni", "place", "at", "jao"], "go to your own places", "command"), (["tm", "apni", "place", "at", "jao"], "go to your place", "command"),
        (["me", "apni", "notebook", "give"], "give me your notebook", "command"), (["me", "apna(zati)", "result", "give"], "show me your result", "command"),
        (["teacher", "to", "apni", "notebook", "give"], "give your notebook to the teacher", "command"),
        (["it", "application(request)", "principal", "to", "give"], "give this application to the principal", "command"),
        (["apny", "papa", "to", "it", "diary", "give"], "give this diary to your father", "command"),
        (["tm", "wrong", "are"], "you are wrong", "statement"), (["tm", "wrong", "not", "are"], "you are not wrong", "negative"),
        (["aap", "true", "are"], "you are right", "statement"), (["i(me)", "wrong", "tha"], "I was wrong", "statement"),
        (["that", "all", "information", "wrong", "is"], "all that information is wrong", "statement"),
        (["it", "information", "true", "is"], "this information is correct", "statement"),
        (["tmhara", "work", "very", "good", "is"], "your work is very good", "statement"), (["tmhara", "work", "complete", "not", "is"], "your work is not finished", "negative"),
        (["what", "tmhara", "work", "complete", "is"], "is your work finished", "question"), (["mera", "work", "complete", "is"], "my work is finished", "statement"),
        (["hmara", "work", "complete", "is"], "our work is finished", "statement"), (["hmara", "school", "very", "good", "is"], "our school is very good", "statement"),
        (["hmary", "school", "in", "1", "library", "is"], "there is a library in our school", "statement"),
        (["hmary", "school", "in", "1", "ground(land)", "is"], "there is a field in our school", "statement"),
        (["hmary", "school", "ka", "discipline", "good", "is"], "the discipline of our school is good", "statement"),
        (["tm", "kesy", "student", "are"], "what kind of student are you", "question"), (["tmhari", "habit", "good", "is"], "your habit is good", "statement"),
        (["first", "work", "again", "play(sports)"], "first work, then play", "command"), (["time", "at", "school", "aao"], "come to school on time", "command"),
        (["tomorrow", "time", "at", "aao"], "come on time tomorrow", "command"), (["tomorrow", "apna(zati)", "uniform(costume)", "new"], "", "skip"),
    ])
    if k[2] == "skip":
        raise Skip
    return list(k[0]), (Q_(k[1]) if k[2] == "question" else S_(k[1])), k[2]


@T("faith.misc", 2)
def t_faith(h: H):
    k = h.g.choice([
        (["allah", "1", "is"], "Allah is one", "statement"), (["we", "muslim", "are"], "we are Muslims", "statement"),
        (["quran", "allah", "of(ki)", "book", "is"], "the Quran is the book of Allah", "statement"),
        (["hazrat-muhammad", "allah", "of(ky)", "apostle", "are"], "Hazrat Muhammad is the Messenger of Allah", "statement"),
        (["hazrat-muhammad", "allah", "of(ky)", "final", "prophet", "are"], "Hazrat Muhammad is the last Prophet of Allah", "statement"),
        (["hazrat-adam", "allah", "of(ky)", "first", "prophet", "are"], "Hazrat Adam is the first Prophet of Allah", "statement"),
        (["hazrat-adam", "alayhe-assallam", "first", "male", "thy"], "Hazrat Adam (peace be upon him) was the first man", "statement"),
        (["eve(first-woman)", "first", "woman", "thi"], "Hazrat Hawa was the first woman", "statement"),
        (["hazrat-abu-bakr", "first", "muslim", "thy"], "", "skip"),
        (["hazrat-abu-bakr", "hazrat-muhammad", "of(ky)", "friend", "thy"], "Hazrat Abu Bakr was a friend of Hazrat Muhammad", "statement"),
        (["hazrat-omar", "very", "wise", "thy"], "Hazrat Omar was very wise", "statement"),
        (["hazrat-osman", "very", "decent", "thy"], "Hazrat Usman was very gentle", "statement"),
        (["hazrat-ali", "very", "wise", "thy"], "Hazrat Ali was very wise", "statement"),
        (["allah", "very", "mercy", "does(krta)", "is"], "Allah is very merciful", "statement"),
        (["allah", "hmari", "help", "does(krta)", "is"], "Allah helps us", "statement"),
        (["allah", "at", "faith", "necessary", "is"], "faith in Allah is essential", "statement"),
        (["monotheism", "at", "faith", "necessary", "is"], "belief in the oneness of Allah is essential", "statement"),
        (["kalmah", "faith", "of(ki)", "foundation", "is"], "the Kalima is the foundation of faith", "statement"),
        (["salat", "all", "muslim", "at", "necessary", "is"], "prayer is a duty for every Muslim", "statement"),
        (["zakat", "poverty", "ka", "right(entitlement)", "is"], "zakat is the right of the poor", "statement"),
        (["fasting", "ka", "very", "reward(spiritual)", "is"], "fasting brings a great reward", "statement"),
        (["help", "ka", "very", "reward(spiritual)", "is"], "helping brings a great reward", "statement"),
        (["heaven", "very", "beautiful", "is"], "heaven is very beautiful", "statement"), (["hell", "very", "fearsome", "is"], "hell is very frightening", "statement"),
        (["satan", "hmara", "enemy", "is"], "Satan is our enemy", "statement"), (["angel", "allah", "ka", "obedience", "krty(do)", "are"], "angels obey Allah", "statement"),
        (["imam", "mosque", "in", "is"], "the imam is in the mosque", "statement"), (["friday", "to", "we", "mosque", "jaein", "gy"], "we will go to the mosque on Friday", "statement"),
        (["it", "quran", "of(ki)", "verse(quran)", "is"], "this is a verse of the Quran", "statement"), (["it", "1", "hadith", "is"], "this is a hadith", "statement"),
        (["jihad", "ka", "purpose", "what", "is"], "what is the purpose of jihad", "question"), (["hajj", "saudi-arabia", "in", "is"], "the Hajj is in Saudi Arabia", "statement"),
        (["grave(burial)", "graveyard", "in", "is"], "the grave is in the graveyard", "statement"), (["it", "allah", "of(ki)", "blessing", "is"], "this is a blessing from Allah", "statement"),
        (["infidel", "allah", "at", "faith", "not", "krty(do)"], "unbelievers do not believe in Allah", "negative"),
        (["christian", "and", "hindu", "p(double-handed-letter)", "in", "are"], "there are Christians and Hindus in Pakistan", "statement"),
    ])
    if k[2] == "skip":
        raise Skip
    return list(k[0]), (Q_(k[1]) if k[2] == "question" else S_(k[1])), k[2]


@T("society.misc", 4)
def t_society(h: H):
    k = h.g.choice([
        (["p(double-handed-letter)", "of(ki)", "population", "very", "is"], "Pakistan has a large population", "statement"),
        (["lahore", "of(ki)", "population", "very", "is"], "Lahore has a large population", "statement"),
        (["p(double-handed-letter)", "in", "4", "province", "are"], "there are four provinces in Pakistan", "statement"),
        (["world", "in", "7", "continent", "are"], "there are seven continents in the world", "statement"),
        (["quaid-e-azam", "hmary", "founder", "thy"], "Quaid-e-Azam was our founder", "statement"),
        (["quaid-e-azam", "1", "lawyer", "thy"], "Quaid-e-Azam was a lawyer", "statement"),
        (["quaid-e-azam", "very", "famous", "are"], "Quaid-e-Azam is very famous", "statement"),
        (["it", "quaid-e-azam", "of(ki)", "photo", "is"], "this is a picture of Quaid-e-Azam", "statement"),
        (["we", "quaid-e-azam", "of(ki)", "respect", "krty(do)", "are"], "we respect Quaid-e-Azam", "statement"),
        (["allama-iqbal", "1", "poet", "thy"], "Allama Iqbal was a poet", "statement"),
        (["allama-iqbal", "sialkot", "from", "thy"], "Allama Iqbal was from Sialkot", "statement"),
        (["it", "allama-iqbal", "of(ki)", "book", "is"], "this is a book by Allama Iqbal", "statement"),
        (["hmara", "country(homeland)", "very", "beautiful", "is"], "our country is very beautiful", "statement"),
        (["hmary", "country(homeland)", "in", "4", "province", "are"], "there are four provinces in our country", "statement"),
        (["hmary", "country(homeland)", "of(ki)", "population", "very", "is"], "our country has a large population", "statement"),
        (["islamabad", "hmary", "country(homeland)", "ka", "1", "beautiful", "city", "is"], "Islamabad is a beautiful city of our country", "statement"),
        (["christian", "and", "hindu", "hmary", "country(homeland)", "in", "are"], "there are Christians and Hindus in our country", "statement"),
        (["it", "tax", "government", "ka", "is"], "this tax is the government's", "statement"),
        (["heaven", "in", "calm", "is"], "there is peace in heaven", "statement"),
        (["it", "allah", "of(ki)", "1", "blessing", "is"], "this is a blessing of Allah", "statement"),
        (["milk", "1", "blessing", "is"], "milk is a blessing", "statement"), (["rain", "1", "blessing", "is"], "rain is a blessing", "statement"),
        (["it", "tree", "ka", "shadow", "is"], "this is the shade of a tree", "statement"),
        (["shadow", "in", "air", "good", "is"], "the air is nice in the shade", "statement"),
        (["year", "in", "4", "weather", "are"], "there are four seasons in a year", "statement"),
        (["p(double-handed-letter)", "1", "beautiful", "country(homeland)", "is"], "Pakistan is a beautiful country", "statement"),
        (["islamabad", "p(double-handed-letter)", "ka", "1", "beautiful", "city", "is"], "Islamabad is a beautiful city of Pakistan", "statement"),
        (["quaid-e-azam", "p(double-handed-letter)", "of(ky)", "founder", "thy"], "Quaid-e-Azam was the founder of Pakistan", "statement"),
        (["allama-iqbal", "hmary", "famous", "poet", "thy"], "Allama Iqbal was our famous poet", "statement"),
        (["allama-iqbal", "ka", "tomb", "lahore", "in", "is"], "Allama Iqbal's tomb is in Lahore", "statement"),
        (["quaid-e-azam", "ka", "tomb", "k(double-handed-letter)", "in", "is"], "Quaid-e-Azam's tomb is in Karachi", "statement"),
        (["august(month)", "in", "freedom", "ka", "celebration", "is"], "the independence celebration is in August", "statement"),
        (["freedom", "1", "blessing", "is"], "freedom is a blessing", "statement"), (["inflation(economic)", "very", "is"], "prices are very high", "statement"),
        (["government", "ny", "new", "tax", "give"], "", "skip"), (["tax", "give", "necessary", "is"], "paying tax is necessary", "statement"),
        (["election", "tomorrow", "are"], "the election is tomorrow", "statement"), (["election", "in", "who", "achievement", "is"], "", "skip"),
        (["prime-minister", "islamabad", "in", "are"], "the prime minister is in Islamabad", "statement"),
        (["law", "all", "of(ky)", "liy(for)", "1", "is"], "the law is the same for everyone", "statement"),
        (["bribery", "1", "sin", "is"], "bribery is a sin", "statement"), (["police-officer", "ny", "thief", "to", "find"], "the policeman looked for the thief", "statement"),
        (["thief", "police-officer", "from", "far", "gia"], "the thief got away from the policeman", "statement"),
        (["judge(noun)", "ny", "penalty", "give"], "the judge gave a fine", "statement"), (["road", "at", "very", "crowd", "is"], "the road is very crowded", "statement"),
        (["market", "in", "very", "crowd", "is"], "the market is very crowded", "statement"), (["market", "in", "very", "noise", "is"], "the market is very noisy", "statement"),
        (["it", "place", "very", "calm", "is"], "this place is very peaceful", "statement"), (["it", "place", "deserted", "is"], "this place is deserted", "statement"),
        (["it", "place", "safe", "not", "is"], "this place is not safe", "negative"), (["it", "road", "shut", "is"], "this road is closed", "statement"),
        (["village", "in", "poverty", "very", "is"], "there is much poverty in the village", "statement"),
        (["hmary", "neighbors", "very", "good", "are"], "our neighbours are very good", "statement"),
        (["hmara", "family", "very", "happiness", "is"], "our family is very happy", "statement"), (["mera", "family", "lahore", "in", "is"], "my family is in Lahore", "statement"),
        (["it", "hmari", "ethnicity", "is"], "", "skip"), (["society", "in", "respect", "necessary", "is"], "respect is important in society", "statement"),
        (["it", "company(corporation)", "very", "famous", "is"], "this company is very famous", "statement"),
        (["it", "advertisement", "tv", "at", "is"], "this advertisement is on TV", "statement"),
        (["emergency", "in", "ambulance", "aaey", "gi"], "an ambulance will come in an emergency", "statement"),
        (["it", "1", "emergency", "is"], "this is an emergency", "statement"), (["volcano", "very", "fearsome", "is"], "a volcano is very frightening", "statement"),
        (["sea", "very", "far", "is"], "the sea is very far", "statement"), (["world", "very", "beautiful", "is"], "the world is very beautiful", "statement"),
        (["it", "collection", "very", "good", "is"], "this collection is very good", "statement"),
        (["exhibition", "in", "various", "photo", "are"], "there are different pictures in the exhibition", "statement"),
        (["market", "in", "various", "fruit", "are"], "there are different fruits in the market", "statement"),
        (["garden", "in", "various", "flower", "are"], "there are different flowers in the garden", "statement"),
        (["zoo", "in", "various", "people", "aaey"], "", "skip"), (["sudden", "rain", "aaei(came)"], "suddenly it rained", "statement"),
        (["sudden", "storm", "aaia(came)"], "suddenly a storm came", "statement"), (["perhaps", "that", "ill", "is"], "maybe he is ill", "statement"),
        (["perhaps", "that", "busy", "is"], "maybe she is busy", "statement"), (["perhaps", "today", "holiday", "is"], "maybe today is a holiday", "statement"),
        (["indeed", "it", "true", "is"], "this is certainly true", "statement"), (["indeed", "that", "aaey", "ga(will)"], "he will certainly come", "statement"),
        (["came-and-went", "shut", "is"], "the traffic is stopped", "statement"), (["middle", "in", "not", "aao"], "do not come in between", "command"),
        (["me", "tmhari", "trouble", "ka", "information", "is"], "", "skip"), (["it", "tmhara", "right(entitlement)", "is"], "this is your right", "statement"),
        (["it", "mera", "right(entitlement)", "is"], "this is my right", "statement"), (["it", "tmhari", "fate", "is"], "this is your fate", "statement"),
        (["it", "meri", "desire", "is"], "this is my wish", "statement"), (["tmhari", "desire", "what", "is"], "what is your wish", "question"),
        (["tmhara", "purpose", "what", "is"], "what is your aim", "question"), (["mera", "purpose", "doctor(physician)", "make", "is"], "", "skip"),
        (["it", "meri", "duty", "is"], "this is my job", "statement"), (["it", "tmhari", "guardianship", "is"], "", "skip"),
        (["fashion", "transform", "rha(-ing-auxiliary-verb)", "is"], "fashion is changing", "statement"),
        (["weather", "transform", "rha(-ing-auxiliary-verb)", "is"], "the weather is changing", "statement"),
        (["time", "transform", "rha(-ing-auxiliary-verb)", "is"], "times are changing", "statement"),
        (["it", "spring(water-basin)", "very", "beautiful", "is"], "this spring is very beautiful", "statement"),
        (["it", "china-clay", "ka", "bottle(noun)", "is"], "", "skip"), (["it", "gold", "ka", "is"], "this is made of gold", "statement"),
        (["it", "silver", "ka", "is"], "this is made of silver", "statement"), (["it", "iron(metal)", "ka", "gate(noun)", "is"], "this is an iron door", "statement"),
        (["factory", "in", "coal", "ka", "use", "is"], "coal is used in the factory", "statement"),
        (["it", "spectacle", "shut", "kro"], "stop this show", "command"), (["feast", "in", "very", "people", "aaey"], "many people came to the feast", "statement"),
        (["wedding", "in", "all", "relative(family)", "aaey"], "all the relatives came to the wedding", "statement"),
        (["procession", "road", "at", "is"], "the procession is on the road", "statement"),
        (["it", "second(unit-of-time)", "in", "aao"], "", "skip"), (["1", "minute(unit-of-time)", "wait", "kro"], "wait one minute", "command"),
        (["5", "minute(unit-of-time)", "wait", "kro"], "wait five minutes", "command"), (["10", "minute(unit-of-time)", "relax", "kro"], "rest for ten minutes", "command"),
        (["half-an-hour", "workout", "kro"], "exercise for half an hour", "command"), (["tomorrow", "until", "wait", "kro"], "wait until tomorrow", "command"),
        (["evening", "until", "work", "kro"], "work until the evening", "command"), (["sunday", "until", "wait", "kro"], "wait until Sunday", "command"),
        (["i(me)", "evening", "until", "office", "in", "am"], "I am at the office until the evening", "statement"),
        (["duck", "canal", "in", "is"], "the duck is in the canal", "statement"), (["fish", "river", "in", "is"], "the fish is in the river", "statement"),
        (["crocodile", "river", "in", "is"], "the crocodile is in the river", "statement"), (["lion", "jungle", "in", "is"], "the lion is in the forest", "statement"),
        (["sparrow", "tree", "at", "is"], "the sparrow is on the tree", "statement"), (["owl", "night", "to", "wake", "is"], "", "skip"),
        (["tortoise", "walk", "rha(-ing-auxiliary-verb)", "is"], "the tortoise is walking", "statement"), (["frog", "canal", "in", "is"], "the frog is in the canal", "statement"),
        (["farmer", "tractor", "at", "is"], "the farmer is on the tractor", "statement"), (["laborer", "factory", "in", "is"], "the labourer is in the factory", "statement"),
        (["shadow", "in", "aao"], "come into the shade", "command"), (["tree", "of(ky)", "shadow", "in", "relax", "kro"], "rest in the shade of the tree", "command"),
        (["it", "sugarcane", "ka", "juice", "is"], "this is sugarcane juice", "statement"), (["it", "mango", "ka", "juice", "is"], "this is mango juice", "statement"),
        (["it", "apple", "ka", "juice", "is"], "this is apple juice", "statement"), (["it", "orange(fruit)", "ka", "juice", "is"], "this is orange juice", "statement"),
        (["it", "cow", "ka", "milk", "is"], "this is cow's milk", "statement"), (["it", "goat", "ka", "milk", "is"], "this is goat's milk", "statement"),
        (["tea", "in", "sugar", "not", "is"], "there is no sugar in the tea", "negative"), (["tea", "in", "milk", "not", "is"], "there is no milk in the tea", "negative"),
        (["soup", "in", "salt", "not", "is"], "there is no salt in the soup", "negative"), (["lentil", "in", "salt", "very", "is"], "there is a lot of salt in the lentils", "statement"),
        (["tea", "very", "hot", "is"], "the tea is very hot", "statement"), (["milk", "hot", "is"], "the milk is hot", "statement"), (["soup", "hot", "is"], "the soup is hot", "statement"),
        (["milk", "spoiled", "is"], "the milk has gone bad", "statement"), (["egg", "spoiled", "is"], "the egg is bad", "statement"),
    ])
    if k[2] == "skip":
        raise Skip
    return list(k[0]), (Q_(k[1]) if k[2] == "question" else S_(k[1])), k[2]


@T("kin.and", 4)
def t_kin_and(h: H):
    o = h.owner("i tm we aap")
    a, b = h.g.pick("KIN"), h.g.pick("KIN")
    if a.g == b.g or a.en == b.en:
        raise Skip
    en = f"{o.en_poss} {a.en} and {b.en}"
    s = Subj(o.of(a) + [a.g, "and", b.g], en, "3", True, "m")
    v = h.g.choice(["go_past", "go_fut", "loc", "adj", "do", "came"], [4, 4, 3, 3, 3, 2])
    if v in ("go_past", "go_fut", "loc"):
        w, c = h.place()
        if w.g in ("washroom", "staffroom", "classroom", "school-canteen", "hostel"):
            raise Skip
        to = h.to_place_en(w, c)
        if v == "go_past":
            return s.direct + [w.g, "gey"], S_(f"{en} went {to}"), "statement"
        if v == "go_fut":
            t, t_en = h.time_fut() if h.g.chance(0.5) else ([], "")
            return h.order(t, s.direct) + [w.g, "jaein", "gy"], S_(h.add_time(f"{en} will go {to}", t_en)), "statement"
        if w.g in ("mountain", "river", "sea", "canal", "graveyard", "tomb"):
            raise Skip
        return s.direct + [w.g, "in", "are"], S_(f"{en} are {h.in_place_en(w, c)}"), "statement"
    if v == "adj":
        ad = h.g.pick("ADJ_P")
        if ad.en.startswith("a "):
            raise Skip
        return s.direct + [ad.g, "are"], S_(f"{en} are {ad.en}"), "statement"
    if v == "came":
        return s.direct + ["hmary", "house", "aaey"], S_(f"{en} came to our house"), "statement"
    n = h.g.choice([x for x in DO_NOUNS if x[2] in ("good", "plain")][:12])
    return s.direct + [n[0], "krty(do)", "are"], S_(f"{en} {n[1]}"), "statement"


@T("cop.big_number", 3)
def t_big_number(h: H):
    n = h.g.pick("NUM_BIG")
    v = h.g.choice(["people", "books", "population", "trees", "years"], [5, 3, 3, 2, 2])
    if v == "people":
        pl = h.g.choice([("school", "the school", ("student", "students")), ("college", "the college", ("student", "students")),
                         ("university", "the university", ("student", "students")), ("factory", "the factory", ("laborer", "labourers")),
                         ("village", "the village", ("people", "people")), ("hostel", "the hostel", ("student", "students")),
                         ("hospital", "the hospital", ("patient(sick)", "patients")), ("stadium", "the stadium", ("people", "people")),
                         ("procession", "the procession", ("people", "people")), ("wedding", "the wedding", ("people", "people")),
                         ("exhibition", "the exhibition", ("people", "people")), ("company(corporation)", "the company", ("laborer", "workers"))])
        if n.g in ("100000", "10000000") and pl[0] not in ("stadium", "procession"):
            raise Skip
        o = h.g.choice(["plain", "our", "q"], [5, 3, 2])
        if o == "our" and pl[0] in ("school", "college", "university", "village", "factory", "hostel", "company(corporation)"):
            return ["hmary", pl[0], "in", n.g, pl[2][0], "are"], S_(f"there are {n.en} {pl[2][1]} in our {pl[1][4:]}"), "statement"
        if o == "q":
            return ["what", pl[0], "in", n.g, pl[2][0], "are"], Q_(f"are there {n.en} {pl[2][1]} in {pl[1]}"), "question"
        return [pl[0], "in", n.g, pl[2][0], "are"], S_(f"there are {n.en} {pl[2][1]} in {pl[1]}"), "statement"
    if v == "books":
        if n.g in ("100000", "10000000"):
            raise Skip
        pl = h.g.choice([("library", "the library", "book", "books"), ("bookshop", "the bookshop", "book", "books"),
                         ("shop", "the shop", "notebook", "notebooks"), ("school", "the school", "chair", "chairs"),
                         ("exhibition", "the exhibition", "photo", "pictures"), ("market", "the market", "shop", "shops")])
        return [pl[0], "in", n.g, pl[2], "are"], S_(f"there are {n.en} {pl[3]} in {pl[1]}"), "statement"
    if v == "population":
        if n.g not in ("10000", "100000", "10000000"):
            raise Skip
        c = h.g.pick("CITY") if n.g != "10000" else W("village", "the village", "mM")
        if n.g == "10000000" and c.g not in ("lahore", "k(double-handed-letter)"):
            raise Skip
        e = c.en if c.g != "village" else "the village"
        return [c.g, "of(ki)", "population", n.g, "is"], S_(f"the population of {e} is {n.en}"), "statement"
    if v == "trees":
        if n.g in ("100000", "10000000"):
            raise Skip
        pl = h.g.choice([("garden", "the garden"), ("jungle", "the forest"), ("village", "the village"), ("city", "the city")])
        w = h.g.choice([("tree", "trees"), ("plants", "plants")])
        return [pl[0], "in", n.g, w[0], "are"], S_(f"there are {n.en} {w[1]} in {pl[1]}"), "statement"
    if n.g not in ("10", "100", "500", "1000"):
        raise Skip
    w = h.g.choice([("it", "tree", "this tree"), ("it", "mosque", "this mosque"), ("it", "castle", "this fort"), ("it", "tomb", "this shrine"),
                    ("it", "city", "this city"), ("it", "village", "this village"), ("hmara", "school", "our school"), ("it", "book", "this book")])
    if n.g == "10" and w[1] in ("castle", "tomb", "city", "village"):
        raise Skip
    if n.g in ("500", "1000") and w[1] in ("school", "book"):
        raise Skip
    return [w[0], w[1], n.g, "year", "before", "ka", "is"], S_(f"{w[2]} is {n.en} years old"), "statement"


@T("cop.between", 2)
def t_between(h: H):
    a, b, c = h.g.pick("PLACE"), h.g.pick("PLACE"), h.g.pick("PLACE")
    bad = ("wedding", "meeting(noun)", "feast", "exhibition", "sea", "mountain", "jungle", "city", "village", "classroom",
           "staffroom", "washroom", "school-canteen", "house")
    if len({a.g, b.g, c.g}) < 3 or a.g in bad or b.g in bad or c.g in bad:
        raise Skip
    k = h.g.choice(["plain", "q", "our"], [5, 2, 3])
    if k == "our":
        return ["hmara", "house", b.g, "and", c.g, "of(ky)", "middle", "is"], S_(f"our house is between {b.the()} and {c.the()}"), "statement"
    if k == "q":
        return ["what", a.g, b.g, "and", c.g, "of(ky)", "middle", "is"], Q_(f"is {a.the()} between {b.the()} and {c.the()}"), "question"
    return [a.g, b.g, "and", c.g, "of(ky)", "middle", "is"], S_(f"{a.the()} is between {b.the()} and {c.the()}"), "statement"


@T("go.how", 3)
def t_how_go(h: H):
    s = h.subject(pron=0.6, kin=0.3, kinds="tm aap he she they we")
    w, c = h.place()
    to = h.to_place_en(w, c)
    k = h.g.choice(["came", "went", "will_go", "will_come"], [3, 3, 4, 2])
    if k == "came":
        return s.direct + [w.g, "kesy", s.came()], Q_(f"how did {s.en} come {to}"), "question"
    if k == "went":
        return s.direct + [w.g, "kesy", s.went()], Q_(f"how did {s.en} go {to}"), "question"
    if k == "will_go":
        return s.direct + [w.g, "kesy", s.subj_form("go"), s.fut()], Q_(f"how will {s.en} go {to}"), "question"
    return s.direct + [w.g, "kesy", s.subj_form("come"), s.fut()], Q_(f"how will {s.en} come {to}"), "question"


@T("do.for_time", 4)
def t_for_time(h: H):
    n = h.g.choice([("1", "one"), ("5", "five"), ("10", "ten"), ("4", "four"), ("6", "six"), ("7", "seven")])
    u = h.g.choice([("minute(unit-of-time)", "minute"), ("second(unit-of-time)", "second"), ("day", "day"), ("week", "week"),
                    ("month", "month"), ("year", "year")], [5, 3, 3, 2, 2, 1])
    act = h.g.choice([("wait", "wait", "kro"), ("relax", "rest", "kro"), ("workout", "exercise", "kro"), ("work", "work", "kro"),
                      ("hard-work", "work hard", "kro"), ("stroll", "walk", "kro"), ("try", "try", "kro"), ("focus", "concentrate", "kro")])
    if u[0] == "second(unit-of-time)" and act[0] not in ("wait", "focus", "relax"):
        raise Skip
    if u[0] in ("day", "week", "month", "year") and act[0] in ("focus",):
        raise Skip
    if u[0] in ("week", "month", "year") and act[0] not in ("work", "hard-work", "wait", "try"):
        raise Skip
    unit_en = u[1] if n[0] == "1" else u[1] + "s"
    dur = [n[0], u[0]]
    k = h.g.choice(["imp", "fut", "hab", "sugg", "until"], [5, 4, 2, 2, 0])
    if k == "imp":
        p = h.pron("tm aap")
        return (p.direct if h.g.chance(0.4) else []) + dur + [act[0], "kro" if p.p == "2t" else "krein"], S_(f"{act[1]} for {n[1]} {unit_en}"), "command"
    s = h.subject()
    if k == "fut":
        return s.direct + dur + [act[0], s.subj_form("do"), s.fut()], S_(f"{s.en} will {act[1]} for {n[1]} {unit_en}"), "statement"
    if k == "hab":
        if u[0] not in ("minute(unit-of-time)",) or act[0] not in ("workout", "relax", "stroll"):
            raise Skip
        return s.direct + ["all", "day"] + dur + [act[0], s.hab(), s.cop()], S_(f"{s.en} {s.pres(act[1])} for {n[1]} {unit_en} every day"), "statement"
    return ["we"] + dur + [act[0], "krein"], S_(f"let us {act[1]} for {n[1]} {unit_en}"), "command"


@T("do.act_upon", 2)
def t_act_upon(h: H):
    o = h.g.choice([(["suggestion"], "the advice"), (["law"], "the law"), (["principle"], "the rules"), (["hadith"], "the hadith"),
                    (["teacher", "of(ki)", "conversation"], "what the teacher says"), (["doctor(physician)", "of(ky)", "suggestion"], "the doctor's advice"),
                    (["apny", "promise"], "your promise"), (["quran"], "the Quran"), (["timetable"], "the timetable"),
                    (["mother", "of(ki)", "conversation"], "what your mother says"), (["papa", "of(ki)", "conversation"], "what your father says")])
    k = h.g.choice(["imp", "hab", "fut", "sugg", "neg"], [5, 3, 2, 2, 2])
    if o[0][0] == "apny" and k != "imp":
        raise Skip
    if k == "imp":
        p = h.pron("tm aap")
        return (p.direct if h.g.chance(0.4) else []) + o[0] + ["at", "act-upon", "kro" if p.p == "2t" else "krein"], S_(f"act on {o[1]}"), "command"
    if k == "sugg":
        return ["we"] + o[0] + ["at", "act-upon", "krein"], S_(f"let us act on {o[1]}"), "command"
    s = h.subject(kinds="i we he she they")
    en_o = o[1].replace("your ", f"{s.en_poss} ") if s.pron else o[1].replace("your ", "their ")
    if k == "hab":
        return s.direct + o[0] + ["at", "act-upon", s.hab(), s.cop()], S_(f"{s.en} {s.pres('act')} on {en_o}"), "statement"
    if k == "fut":
        return s.direct + o[0] + ["at", "act-upon", s.subj_form("do"), s.fut()], S_(f"{s.en} will act on {en_o}"), "statement"
    return s.direct + o[0] + ["at", "act-upon", "not", s.hab()], S_(f"{s.en} {s.do_en()} not act on {en_o}"), "negative"


@T("stem.builders", 3)
def t_builders(h: H):
    b = h.g.choice([(["government"], "the government", "f"), (["laborer"], "the labourers", "m"), (["we"], "we", "p"),
                    (["hmari", "government"], "our government", "f"), (["it", "company(corporation)"], "this company", "f"),
                    (["nawab"], "the nawab", "m"), (["chairman"], "the chairman", "m"), (["prime-minister"], "the prime minister", "m")],
                   [5, 3, 2, 2, 2, 0.5, 1, 1.5])
    w = h.g.choice([W("road", "road", "f"), W("hospital", "hospital", "m"), W("school", "school", "m"), W("mosque", "mosque", "f"),
                    W("canal", "canal", "f"), W("factory", "factory", "f"), W("university", "university", "f"), W("airport", "airport", "m"),
                    W("stadium", "stadium", "m"), W("library", "library", "f"), W("college", "college", "m"), W("museum", "museum", "m"),
                    W("zoo", "zoo", "m"), W("garden", "garden", "m"), W("post-office", "post office", "m")])
    loc = h.g.choice([([], ""), (["village", "in"], " in the village"), (["hmary", "city", "in"], " in our city"), (["here"], " here")])
    if loc[0][:1] == ["village"] and w.g in ("university", "airport", "stadium", "museum", "zoo"):
        raise Skip
    c = h.g.pick("CITY") if h.g.chance(0.4) else None
    if c is not None:
        loc = ([c.g, "in"], " in " + c.en)
    prog = {"f": "rhi(-ing-auxiliary-verb)", "m": "rha(-ing-auxiliary-verb)", "p": "rhy(-ing-auxiliary-verb)"}[b[2]]
    fut = {"f": "gi", "m": "ga(will)", "p": "gy"}[b[2]]
    plural_subj = b[2] == "p" or b[1] == "the labourers"
    if b[1] == "the labourers":
        prog, fut = "rhy(-ing-auxiliary-verb)", "gy"
    cop, be = ("are", "are") if plural_subj else ("is", "is")
    art = a_an("new " + w.en)
    k = h.g.choice(["prog", "fut", "neg", "q"], [5, 4, 1.5, 2])
    if k == "prog":
        return b[0] + loc[0] + ["1", "new", w.g, "make", prog, cop], S_(f"{b[1]} {be} building {art}{loc[1]}"), "statement"
    if k == "fut":
        return b[0] + loc[0] + ["1", "new", w.g, "make", fut], S_(f"{b[1]} will build {art}{loc[1]}"), "statement"
    if k == "neg":
        return b[0] + loc[0] + ["new", w.g, "not", "make", prog], S_(f"{b[1]} {be} not building a new {w.en}{loc[1]}"), "negative"
    return ["what"] + b[0] + loc[0] + ["new", w.g, "make", prog, cop], Q_(f"{be} {b[1]} building a new {w.en}{loc[1]}"), "question"


@T("cop.odd_person", 3)
def t_odd_person(h: H):
    w = h.g.pick("ODD_PERSON")
    k = h.g.choice(["that_man", "who", "loc", "came", "not", "see"], [5, 2, 3, 2, 2, 2])
    art = w.en if w.en[:1].isupper() else w.a()
    if w.en[:1].isupper():
        art = a_an(w.en)
    if k == "that_man":
        m = h.g.choice([("male", "man"), ("woman", "woman"), ("boy", "boy"), ("old-man", "old man")], [5, 1, 2, 1])
        if m[0] == "woman" and w.g in ("chairman", "nawab", "chaudhary", "imam"):
            raise Skip
        return ["that", m[0], w.g, "is"], S_(f"that {m[1]} is {art}"), "statement"
    if k == "who":
        if w.en[:1].isupper():
            raise Skip
        return ["that", w.g, "who", "is"], Q_(f"who is that {w.en}"), "question"
    if w.g in ("christian", "hindu", "infidel", "fool", "miser", "enemy", "founder"):
        raise Skip
    if k == "loc":
        pl = {"thief": ("prison"), "imam": "mosque"}.get(w.g)
        p = h.g.choice([("market", "in the market"), ("office", "in the office"), ("village", "in the village"), ("city", "in the city"),
                        ("mosque", "in the mosque"), ("road", "on the road"), ("here", "here"), ("there", "there")])
        del pl
        if p[0] == "mosque" and w.g not in ("imam", "beggar"):
            raise Skip
        if p[0] in ("here", "there"):
            return [w.g, p[0], "is"], S_(f"the {w.en} is {p[1]}"), "statement"
        return [w.g, p[0], "at" if p[0] == "road" else "in", "is"], S_(f"the {w.en} is {p[1]}"), "statement"
    if k == "came":
        return ["today", w.g, "hmary", "village" if w.g != "prime-minister" else "city", "aaia(came)"], \
            S_(f"the {w.en} came to our {'village' if w.g != 'prime-minister' else 'city'} today"), "statement"
    if k == "not":
        return ["that", w.g, "not", "is"], S_(f"he is not {art}"), "negative"
    s = h.subject(pron=0.7, kin=0.3, kinds="i we he she they", group=0)
    return s.erg() + ["1", w.g, "dikha"], S_(f"{s.en} saw {art}"), "statement"


@T("faith.respect", 2)
def t_hazrat(h: H):
    w = h.g.choice([("hazrat-muhammad", "Hazrat Muhammad"), ("hazrat-abu-bakr", "Hazrat Abu Bakr"), ("hazrat-omar", "Hazrat Omar"),
                    ("hazrat-osman", "Hazrat Usman"), ("hazrat-ali", "Hazrat Ali"), ("hazrat-adam", "Hazrat Adam"),
                    ("prophet", "the prophets"), ("apostle", "the messengers of Allah"), ("angel", "the angels"),
                    ("quran", "the Quran"), ("hadith", "the Hadith"), ("kalmah", "the Kalima"), ("verse(quran)", "the verses of the Quran")],
                   [4, 2, 2, 2, 2, 2, 2, 1, 1, 3, 2, 1, 1])
    person = w[0].startswith("hazrat") or w[0] in ("prophet", "apostle", "angel")
    k = h.g.choice(["respect", "respect_imp", "story", "trait", "faith", "book"], [4, 3, 3, 4, 3, 2])
    if k == "respect":
        s = h.pron("i we he she they")
        return s.direct + [w[0], "of(ki)", "respect", s.hab(), s.cop()], S_(f"{s.en} {s.pres('respect')} {w[1]}"), "statement"
    if k == "respect_imp":
        p = h.pron("tm aap")
        return (p.direct if h.g.chance(0.3) else []) + [w[0], "of(ki)", "respect", "kro" if p.p == "2t" else "krein"], S_(f"respect {w[1]}"), "command"
    if k == "story":
        if not person:
            raise Skip
        d = h.g.choice([("story", "story", "f"), ("book", "book", "f"), ("program", "programme", "m"), ("movie", "film", "f")], [5, 3, 1, 0.5])
        return ["it", d[0], w[0], "ka" if d[2] == "m" else "of(ki)", "is"], S_(f"this {d[1]} is about {w[1]}"), "statement"
    if k == "trait":
        if not w[0].startswith("hazrat"):
            raise Skip
        a = h.g.choice([("true", "truthful"), ("wise", "wise"), ("decent", "noble"), ("good", "good"), ("calm", "calm")])
        alay = ["alayhe-assallam"] if w[0] == "hazrat-adam" and h.g.chance(0.5) else []
        return [w[0]] + alay + ["very", a[0], "thy"], S_(f"{w[1]} was very {a[1]}"), "statement"
    if k == "faith":
        if w[0] not in ("prophet", "apostle", "angel", "quran", "hazrat-muhammad"):
            raise Skip
        s = h.pron("i we")
        return [s.owner and POSS[s.owner][0], w[0], "at", "faith", "is"], S_(f"{s.en} {s.pres('believe')} in {w[1]}"), "statement"
    if person:
        raise Skip
    o = h.owner("i tm we aap he she")
    return o.of(W("book", "book", "f"), True) + ["book", "in", w[0], "is"], S_(f"{w[1]} is in {o.en_poss} book"), "statement"


@T("school.grammar", 2)
def t_grammar(h: H):
    g_ = h.g.choice([("singular", "singular"), ("plural", "plural"), ("masculine", "masculine"), ("feminine", "feminine")])
    d = h.g.choice([("it", "this"), ("that", "that")])
    k = h.g.choice(["is", "not", "q", "was", "name"], [5, 3, 3, 1, 2])
    if k == "is":
        return [d[0], "word", g_[0], "is"], S_(f"{d[1]} word is {g_[1]}"), "statement"
    if k == "not":
        return [d[0], "word", g_[0], "not", "is"], S_(f"{d[1]} word is not {g_[1]}"), "negative"
    if k == "q":
        return ["what", d[0], "word", g_[0], "is"], Q_(f"is {d[1]} word {g_[1]}"), "question"
    if k == "was":
        return ["first", "word", g_[0], "tha"], S_(f"the first word was {g_[1]}"), "statement"
    return [d[0], "name", g_[0], "is"], S_(f"{d[1]} name is {g_[1]}"), "statement"


@T("mod.perhaps", 4)
def t_perhaps(h: H):
    m = h.g.choice([("perhaps", "maybe {}"), ("indeed", "{} for sure")], [5, 3])
    k = h.g.choice(["adj", "loc", "go", "come", "event"], [4, 3, 4, 3, 2])
    if k == "adj":
        s = h.subject(pron=0.4, kin=0.5, kinds="he she they tm")
        a = h.g.pick("ADJ_P")
        if a.en.startswith("a "):
            raise Skip
        core, en = s.direct + [a.g, s.cop()], f"{s.en} {s.be()} {a.en}"
    elif k == "loc":
        s = h.subject(pron=0.4, kin=0.5, kinds="he she they")
        w = h.g.pick("PLACE")
        if w.g in ("mountain", "river", "sea", "canal", "graveyard", "tomb"):
            raise Skip
        core, en = s.direct + [w.g, "in", s.cop()], f"{s.en} {s.be()} {h.in_place_en(w, 'PLACE')}"
    elif k == "go":
        s = h.subject(kinds="i we he she they")
        w, c = h.place()
        t, t_en = h.time_fut() if h.g.chance(0.5) else ([], "")
        core, en = s.direct + t + [w.g, s.subj_form("go"), s.fut()], h.add_time(f"{s.en} will go {h.to_place_en(w, c)}", t_en)
    elif k == "come":
        s = h.subject(pron=0.3, kin=0.6, kinds="he she they")
        t, t_en = h.time_fut()
        core, en = s.direct + t + [s.subj_form("come"), s.fut()], h.add_time(f"{s.en} will come", t_en)
    else:
        e = h.g.pick("EVENT")
        if e.g in ("birthday", "result", "salat", "hajj", "break(pause)", "assembly(congregation)"):
            raise Skip
        t = h.g.choice([("today", "today"), ("tomorrow", "tomorrow"), ("day-after-tomorrow", "the day after tomorrow")])
        core, en = [t[0], e.g, "is"], f"{e.the()} is {t[1]}"
    return [m[0]] + core, S_(m[1].format(en)), "statement"


@T("cop.crowd", 3)
def t_crowd(h: H):
    pl = h.g.choice([("market", "the market"), ("bus-stop", "the bus stop"), ("railway-station", "the railway station"),
                     ("hospital", "the hospital"), ("bank(institution)", "the bank"), ("airport", "the airport"),
                     ("wedding", "the wedding"), ("exhibition", "the exhibition"), ("shop", "the shop"), ("road", "the road"),
                     ("streets", "the street"), ("stadium", "the stadium"), ("zoo", "the zoo"), ("school-canteen", "the school canteen"),
                     ("classroom", "the classroom"), ("mosque", "the mosque"), ("city", "the city"), ("bus", "the bus"),
                     ("train(vehicle)", "the train"), ("restaurant", "the restaurant"), ("library", "the library"),
                     ("village", "the village"), ("office", "the office"), ("garden", "the garden")])
    post = "at" if pl[0] in ("road", "bus-stop", "railway-station", "airport") else "in"
    what = h.g.choice([("crowd", "crowded", "a crowd"), ("noise", "noisy", "noise"), ("calm", "quiet", "peace")], [5, 4, 2])
    if what[0] == "calm" and pl[0] not in ("library", "mosque", "village", "garden", "classroom", "office", "streets"):
        raise Skip
    t = h.g.choice([([], ""), (["today"], " today"), (["morning"], " in the morning"), (["evening", "to"], " in the evening"),
                    (["sunday", "to"], " on Sunday")], [5, 3, 1, 1, 1])
    k = h.g.choice(["very", "plain", "neg", "q", "was"], [5, 3, 2, 2, 2])
    if k == "very":
        return t[0] + [pl[0], post, "very", what[0], "is"], S_(f"{pl[1]} is very {what[1]}{t[1]}"), "statement"
    if k == "plain":
        return t[0] + [pl[0], post, what[0], "is"], S_(f"{pl[1]} is {what[1]}{t[1]}"), "statement"
    if k == "neg":
        return t[0] + [pl[0], post, what[0], "not", "is"], S_(f"{pl[1]} is not {what[1]}{t[1]}"), "negative"
    if k == "q":
        return ["what"] + t[0] + [pl[0], post, what[0], "is"], Q_(f"is {pl[1]} {what[1]}{t[1]}"), "question"
    was = "thi" if what[0] != "noise" and what[0] != "calm" and False else ("tha")
    return [pl[0], post, "very", what[0], was], S_(f"{pl[1]} was very {what[1]}"), "statement"


@T("cop.first_last", 3)
def t_first_last(h: H):
    k = h.g.choice(["day", "month", "exam", "family", "date", "world", "air", "tax", "name"], [3, 2, 3, 4, 3, 2, 2, 2, 2])
    if k == "day":
        f = h.g.choice([("first", "first"), ("final", "last")])
        w = h.g.choice([("school", "school"), ("college", "college"), ("university", "university"), ("examination", "the exams"),
                        ("holiday", "the holidays"), ("duty", "the job"), ("exhibition", "the exhibition"), ("competition", "the competition")])
        t = h.g.choice([("today", "today is"), ("tomorrow", "tomorrow is")])
        return [t[0], w[0], "ka", f[0], "day", "is"], S_(f"{t[1]} the {f[1]} day of {w[1]}"), "statement"
    if k == "month":
        o = h.g.choice([(["january", "year", "ka", "first", "month", "is"], "January is the first month of the year"),
                        (["december", "year", "ka", "final", "month", "is"], "December is the last month of the year"),
                        (["sunday", "week", "ka", "final", "day", "is"], "Sunday is the last day of the week"),
                        (["m(double-handed-letter)", "week", "ka", "first", "day", "is"], "Monday is the first day of the week"),
                        (["today", "month", "ka", "final", "day", "is"], "today is the last day of the month"),
                        (["today", "year", "ka", "final", "day", "is"], "today is the last day of the year"),
                        (["today", "month", "ka", "first", "day", "is"], "today is the first day of the month"),
                        (["it", "week", "ka", "final", "day", "is"], "this is the last day of the week")])
        return list(o[0]), S_(o[1]), "statement"
    if k == "exam":
        o = h.owner("i tm we aap he she")
        f = h.g.choice([("first", "first"), ("final", "last")])
        e = h.g.choice([W("examination", "exam", "m"), W("competition", "competition", "m"), W("result", "result", "m"),
                        W("duty", "job", "f"), W("meeting(noun)", "meeting", "f"), W("holiday", "holiday", "f")])
        t = h.g.choice([("it", "this"), ("today", "today"), ("tomorrow", "tomorrow")])
        return [t[0]] + o.of(e) + [f[0], e.g, "is"], S_(f"{t[1]} is {o.en_poss} {f[1]} {e.en}"), "statement"
    if k == "family":
        o = h.owner("i tm we aap he she")
        fam = W("family", "family", "m")
        v = h.g.choice(["city", "count", "adj", "with"], [4, 4, 3, 2])
        if v == "city":
            c = h.g.pick(h.g.choice(["CITY", "COUNTRY"], [4, 1]))
            return o.of(fam) + ["family", c.g, "in", "is"], S_(f"{o.en_poss} family is in {c.en}"), "statement"
        if v == "count":
            n = h.g.pick("NUM")
            return o.of(fam, True) + ["family", "in", n.g, "people", "are"], S_(f"there are {n.en} people in {o.en_poss} family"), "statement"
        if v == "adj":
            a = h.g.choice([("happiness", "happy"), ("famous", "famous"), ("decent", "respectable"), ("poverty", "poor"),
                            ("wealth", "rich"), ("good", "good"), ("upset", "worried")])
            return o.of(fam) + ["family", "very", a[0], "is"], S_(f"{o.en_poss} family is very {a[1]}"), "statement"
        s = h.pron("i we he she they")
        t, t_en = h.time_fut()
        w, c = h.place()
        own = {"i(me)": "my", "we": "our"}.get(s.pron or "") or ("their" if s.pl else ("her" if s.gen == "f" else "his"))
        return s.direct + t + ["apny", "family", "of(ky)", "with", w.g, s.subj_form("go"), s.fut()], \
            S_(h.add_time(f"{s.en} will go {h.to_place_en(w, c)} with {own} family", t_en)), "statement"
    if k == "date":
        v = h.g.choice(["what", "event", "today"], [2, 5, 3])
        if v == "what":
            t = h.g.choice([("today", "today"), ("tomorrow", "tomorrow")])
            return [t[0], "date(calendar)", "what", "is"], Q_(f"what is the date {t[1]}"), "question"
        n, m = h.g.pick("NUM"), h.g.pick("MONTH")
        if v == "today":
            return ["today", "of(ki)", "date(calendar)", n.g, m.g, "is"], S_(f"today's date is the {ORD[n.en]} of {m.en}"), "statement"
        e = h.g.choice([("wedding", "the wedding"), ("examination", "the exam"), ("meeting(noun)", "the meeting"), ("election", "the election"),
                        ("competition", "the competition"), ("exhibition", "the exhibition"), ("result", "the result"), ("feast", "the feast")])
        return [e[0], "of(ki)", "date(calendar)", n.g, m.g, "is"], S_(f"the date of {e[1]} is the {ORD[n.en]} of {m.en}"), "statement"
    if k == "world":
        o = h.g.choice([(["world", "in", "very", "country(homeland)", "are"], "there are many countries in the world"),
                        (["world", "in", "various", "people", "are"], "there are different people in the world"),
                        (["australia", "1", "continent", "is"], "Australia is a continent"),
                        (["p(double-handed-letter)", "it", "continent", "in", "is"], "Pakistan is in this continent"),
                        (["hmari", "world", "very", "beautiful", "is"], "our world is very beautiful"),
                        (["world", "in", "calm", "necessary", "is"], "peace is needed in the world"),
                        (["society", "in", "law", "necessary", "is"], "law is needed in society"),
                        (["society", "in", "all", "people", "1", "are"], "all people are equal in society"),
                        (["hmary", "society", "in", "poverty", "very", "is"], "there is much poverty in our society"),
                        (["it", "all", "world", "in", "famous", "is"], "this is famous all over the world"),
                        (["all", "ethnicity", "of(ky)", "people", "here", "are"], "people of every ethnic group are here"),
                        (["it", "tmhari", "fate", "is"], "this is your fate"), (["fate", "at", "faith", "necessary", "is"], "belief in fate is essential")])
        return list(o[0]), S_(o[1]), "statement"
    if k == "air":
        a = h.g.choice([("quick", "strong"), ("cold", "cold"), ("hot", "hot"), ("good", "fresh"), ("pleasant", "pleasant")])
        g_ = ["very", a[0]] if h.g.chance(0.5) else [a[0]]
        if a[0] == "cold":
            return ["today", "air", "in", "cold", "is"], S_("the wind is cold today"), "statement"
        t = h.g.choice([(["today"], " today"), ([], ""), (["morning"], " in the morning"), (["evening", "to"], " in the evening"),
                        (["village", "in"], " in the village"), (["mountain", "at"], " in the mountains")])
        return t[0] + ["air"] + g_ + ["is"], S_(f"the wind is {'very ' if len(g_) == 2 else ''}{a[1]}{t[1]}"), "statement"
    if k == "tax":
        o = h.g.choice([(["it", "tax", "very", "is"], "this tax is very high"), (["me", "penalty", "give", "necessary", "is"], ""),
                        (["it", "penalty", "very", "is"], "this fine is very high"), (["penalty", "ka", "final", "day", "tomorrow", "is"], "the last day for the fine is tomorrow"),
                        (["tax", "ka", "final", "day", "today", "is"], "today is the last day for the tax"),
                        (["it", "unnecessary", "tax", "is"], "this is a pointless tax"), (["it", "unnecessary", "work", "is"], "this is pointless work"),
                        (["it", "unnecessary", "conversation", "is"], "this is pointless talk"), (["unnecessary", "conversation", "not", "kro"], "do not talk nonsense"),
                        (["unnecessary", "noise", "not", "kro"], "do not make pointless noise"), (["it", "mera", "right(entitlement)", "is"], "this is my right"),
                        (["it", "all", "ka", "right(entitlement)", "is"], "this is everyone's right"), (["it", "student", "ka", "right(entitlement)", "is"], "this is a student's right"),
                        (["freedom", "hmara", "right(entitlement)", "is"], "freedom is our right"), (["it", "meri", "desire", "is"], "this is my wish"),
                        (["it", "meri", "final", "desire", "is"], "this is my last wish"), (["meri", "desire", "complete", "is"], ""),
                        (["came-and-went", "shut", "is"], "the traffic is stopped"), (["today", "came-and-went", "very", "is"], "there is a lot of traffic today"),
                        (["it", "1", "emergency", "is"], "this is an emergency"), (["emergency", "in", "it", "gate(noun)", "use", "kro"], "use this door in an emergency"),
                        (["it", "collection", "meri", "sister", "ka", "is"], "this collection is my sister's"), (["it", "photo", "ka", "collection", "is"], "this is a collection of pictures"),
                        (["it", "book", "story", "ka", "collection", "is"], "this book is a collection of stories"),
                        (["defamation", "from", "far", "rho(-ing-auxiliary-verb)"], "stay away from disgrace"),
                        (["it", "spring(water-basin)", "mountain", "in", "is"], "this spring is in the mountains"),
                        (["tree", "ka", "shadow", "good", "is"], "the shade of the tree is good"), (["shadow", "in", "relax", "kro"], "rest in the shade")])
        if not o[1]:
            raise Skip
        kind = "command" if o[0][-1] in ("kro", "rho(-ing-auxiliary-verb)") else "statement"
        return list(o[0]), S_(o[1]), kind
    o = h.owner("i we he she")
    nm = W("name", "name", "m")
    v = h.g.choice([("it", "this is {} name", "statement", []), ("that", "that is {} name", "statement", []),
                    ("it", "this is not {} name", "negative", ["not"])])
    return [v[0]] + o.of(nm) + ["name"] + v[3] + ["is"], S_(v[1].format(o.en_poss)), v[2]


@T("faith.prayer", 3)
def t_prayer(h: H):
    p = h.g.pick("PRAYER")
    k = h.g.choice(["went", "will", "when", "must", "not_time", "mosque"], [4, 4, 2, 2, 2, 2])
    if k in ("went", "will"):
        s = h.subject(pron=0.5, kin=0.45, kinds="i we he they", group=0)
        if s.gen == "f":
            raise Skip
        if k == "went":
            return s.direct + [p.g, "of(ky)", "liy(for)", "mosque", s.went()], S_(f"{s.en} went to the mosque for the {p.en} prayer"), "statement"
        return s.direct + [p.g, "of(ky)", "liy(for)", "mosque", s.subj_form("go"), s.fut()], S_(f"{s.en} will go to the mosque for the {p.en} prayer"), "statement"
    if k == "when":
        return [p.g, "ka", "time", "when", "is"], Q_(f"when is the time for the {p.en} prayer"), "question"
    if k == "must":
        return [p.g, "of(ki)", "salat", "necessary", "is"], S_(f"the {p.en} prayer is obligatory"), "statement"
    if k == "not_time":
        return ["ab", p.g, "ka", "time", "not", "is"], S_(f"it is not time for the {p.en} prayer now"), "negative"
    return [p.g, "of(ki)", "salat", "mosque", "in", "is"], S_(f"the {p.en} prayer is at the mosque"), "statement"


@T("mod.misc", 4)
def t_mod_misc(h: H):
    k = h.g.choice(["sudden", "until", "various"], [3, 4, 4])
    if k == "sudden":
        v = h.g.choice(["kin", "weather", "veh"], [5, 2, 2])
        if v == "kin":
            s = h.kin()
            o = h.g.choice([([], ""), (["hmary", "house"], " to our house"), (["school"], " to school"), (["office"], " to the office")])
            return ["sudden"] + s.direct + o[0] + [s.came()], S_(f"suddenly {s.en} came{o[1]}"), "statement"
        if v == "weather":
            w = h.g.choice([("rain", "aaei(came)", "it started to rain"), ("storm", "aaia(came)", "a storm came"),
                            ("hailstorm", "aaei(came)", "a hailstorm came")])
            return ["sudden", w[0], w[1]], S_(f"suddenly {w[2]}"), "statement"
        vv = h.g.choice([W("bus", "bus", "f"), W("train(vehicle)", "train", "f"), W("ambulance", "ambulance", "f"), W("car", "car", "f"),
                         W("rickshaw", "rickshaw", "m")])
        return ["sudden", "1", vv.g, "aaei(came)" if vv.gen == "f" else "aaia(came)"], S_(f"suddenly {a_an(vv.en)} came"), "statement"
    if k == "until":
        t = h.g.choice([(["tomorrow"], "tomorrow"), (["evening"], "the evening"), (["night"], "night"), (["noon"], "noon"),
                        (["sunday"], "Sunday"), (["friday"], "Friday"), (["next", "week"], "next week"), (["next", "month"], "next month"),
                        (["morning"], "the morning"), (["day-after-tomorrow"], "the day after tomorrow")])
        v = h.g.choice(["do", "loc", "shut", "holiday"], [5, 3, 3, 2])
        if v == "do":
            a = h.g.choice([("wait", "wait"), ("work", "work"), ("relax", "rest"), ("try", "keep trying"), ("hard-work", "work hard")])
            if h.g.chance(0.5):
                p = h.pron("tm aap")
                return (p.direct if h.g.chance(0.3) else []) + t[0] + ["until", a[0], "kro" if p.p == "2t" else "krein"], S_(f"{a[1]} until {t[1]}"), "command"
            s = h.subject()
            return s.direct + t[0] + ["until", a[0], s.subj_form("do"), s.fut()], S_(f"{s.en} will {a[1]} until {t[1]}"), "statement"
        if v == "loc":
            s = h.subject(pron=0.5, kin=0.4)
            w = h.g.choice([("office", "at the office"), ("school", "at school"), ("house", "at home"), ("hospital", "in the hospital"),
                            ("village", "in the village"), ("lahore", "in Lahore"), ("hostel", "in the hostel"), ("murree", "in Murree")])
            return s.direct + t[0] + ["until", w[0], "in", s.cop()], S_(f"{s.en} {s.be()} {w[1]} until {t[1]}"), "statement"
        if v == "shut":
            w = h.g.choice([("school", "the school"), ("bank(institution)", "the bank"), ("market", "the market"), ("office", "the office"),
                            ("road", "the road"), ("library", "the library"), ("shop", "the shop"), ("college", "the college")])
            return [w[0]] + t[0] + ["until", "shut", "is"], S_(f"{w[1]} is closed until {t[1]}"), "statement"
        return t[0] + ["until", "holiday", "is"], S_(f"it is a holiday until {t[1]}"), "statement"
    pl = h.g.choice([("market", "the market", [("fruit", "fruits"), ("vegetables", "vegetables"), ("shop", "shops"), ("sweets", "sweets")]),
                     ("garden", "the garden", [("flower", "flowers"), ("tree", "trees"), ("plants", "plants")]),
                     ("library", "the library", [("book", "books"), ("newspaper", "newspapers")]),
                     ("exhibition", "the exhibition", [("photo", "pictures"), ("book", "books"), ("tools", "tools"), ("camera", "cameras")]),
                     ("shop", "the shop", [("pen", "pens"), ("notebook", "notebooks"), ("bag(noun)", "bags"), ("shirt", "shirts"), ("slippers", "shoes"),
                                           ("toffee", "toffees"), ("biscuit", "biscuits"), ("scarf", "scarves")]),
                     ("city", "the city", [("people", "people"), ("shop", "shops"), ("road", "roads")]),
                     ("school", "the school", [("classroom", "classrooms"), ("teacher", "teachers")]),
                     ("jungle", "the forest", [("tree", "trees"), ("plants", "plants")]),
                     ("p(double-handed-letter)", "Pakistan", [("fruit", "fruits"), ("weather", "seasons"), ("city", "cities"), ("people", "peoples")])])
    w = h.g.choice(pl[2])
    v = h.g.choice(["plain", "our", "color", "q"], [5, 2, 3, 2])
    if v == "plain":
        return [pl[0], "in", "various", w[0], "are"], S_(f"there are different {w[1]} in {pl[1]}"), "statement"
    if v == "our" and pl[0] in ("garden", "shop", "city", "school", "library"):
        return ["hmary", pl[0], "in", "various", w[0], "are"], S_(f"there are different {w[1]} in our {pl[1][4:]}"), "statement"
    if v == "color" and w[0] in ("flower", "pen", "bag(noun)", "shirt", "slippers", "scarf", "notebook"):
        return [pl[0], "in", "various", "color", "of(ky)", w[0], "are"], S_(f"there are {w[1]} of different colours in {pl[1]}"), "statement"
    if v == "q":
        return ["what", pl[0], "in", "various", w[0], "are"], Q_(f"are there different {w[1]} in {pl[1]}"), "question"
    raise Skip


@T("idea.stay_away", 2)
def t_stay_away(h: H):
    w = h.g.pick("BAD_THING") if h.g.chance(0.8) else W("satan", "Satan")
    if w.g in ("poverty", "inflation(economic)", "penalty", "excuse(justification)", "rumor", "damage"):
        raise Skip
    k = h.g.choice(["rho", "hab", "sugg"], [5, 2, 2])
    if k == "rho":
        return [w.g, "from", "far", "rho(-ing-auxiliary-verb)"], S_(f"stay away from {w.en}"), "command"
    if k == "sugg":
        return ["always", w.g, "from", "far", "rho(-ing-auxiliary-verb)"], S_(f"always stay away from {w.en}"), "command"
    return ["good", "people", w.g, "from", "far", "are"], S_(f"good people are far from {w.en}"), "statement"


# ================================================================================================ letters
URDU_LETTERS = {"aein": "ain", "alif-mad": "alif madd", "cey": "zhe", "chey": "che", "do-chashmi-heh": "do-chashmi he",
                "gaein": "ghain", "gol-heh": "gol he", "jeem": "jeem", "khhey": "khe", "noon-guna": "noon ghunna", "rrey": "rre",
                "sheen": "sheen", "suaad": "suad", "tey": "te", "toey": "toe", "zaal": "zaal", "zoein": "zoe", "zuaad": "zuad"}


def letter_words(glosses: list[str]) -> list[W]:
    """The letter signs, used ONLY as letters (never as the day, city or number that the HFAD word list also files
    under some of them)."""
    out = []
    for g in glosses:
        if g.endswith("(double-handed-letter)"):
            out.append(W(g, f"the letter {g[0].upper()} (two-handed sign)", "mM"))
        elif g.endswith("(single-handed-letter)"):
            out.append(W(g, f"the letter {g[0].upper()} (one-handed sign)", "mM"))
        elif g in URDU_LETTERS:
            out.append(W(g, f"the Urdu letter {URDU_LETTERS[g]}", "mM"))
    return out


@T("letters.this_is", 3)
def t_letters(h: H):
    a = h.g.pick("LETTER")
    k = h.g.choice(["is", "not", "q", "that", "look", "word", "word_not", "then", "two"], [5, 2, 3, 2, 3, 3, 2, 2, 2])
    if k == "is":
        return ["it", a.g, "is"], S_(f"this is {a.en}"), "statement"
    if k == "not":
        return ["it", a.g, "not", "is"], S_(f"this is not {a.en}"), "negative"
    if k == "q":
        return ["what", "it", a.g, "is"], Q_(f"is this {a.en}"), "question"
    if k == "that":
        return ["that", a.g, "is"], S_(f"that is {a.en}"), "statement"
    if k == "look":
        return [a.g, "dekho"], S_(f"look at {a.en}"), "command"
    if k == "word":
        return ["it", "word", "in", a.g, "is"], S_(f"this word has {a.en}"), "statement"
    if k == "word_not":
        return ["it", "word", "in", a.g, "not", "is"], S_(f"this word does not have {a.en}"), "negative"
    b = h.g.pick("LETTER")
    if b.g == a.g or (a.g in URDU_LETTERS) != (b.g in URDU_LETTERS):
        raise Skip
    if k == "then":
        return ["first", a.g, "again", b.g], S_(f"first {a.en}, then {b.en}"), "statement"
    return [a.g, "and", b.g, "dekho"], S_(f"look at {a.en} and {b.en}"), "command"


# ================================================================================================ short sentences
def bare_person(h: H) -> Subj:
    """A person named by one sign: "mother", "teacher", "boy" (no possessive)."""
    w = h.g.pick(h.g.choice(["KIN", "PERSON"], [3, 2]))
    en = cap(w.en) if w.g in ("mother", "papa", "paternal-grandfather", "paternal-grandmother", "maternal-grandfather",
                              "maternal-grandmother") else w.the()
    s = noun_subj(w, en=en)
    s.noun = w
    return s


def short_noun(h: H) -> W:
    c = h.g.choice(["SCHOOL_THING", "THING", "VEHICLE", "FRUIT", "VEG", "FOOD", "DRINK", "ANIMAL"], [8, 4, 3, 3, 2, 3, 1.5, 4])
    return h.g.pick(c)


@T("short.phrase2", 22)
def t_short_phrase(h: H):
    """Two signs: a noun phrase said on its own (an answer, a label, pointing at something)."""
    k = h.g.choice(["adj", "poss", "det", "num", "poss_kin", "det_person", "very", "not", "place"], [6, 5, 4, 5, 3, 2, 2, 2, 3])
    if k == "adj":
        w = short_noun(h)
        ag, aen = thing_adj(h, w)
        if ag == "ill":
            raise Skip
        return [ag, w.g], S_((aen + " " + w.en) if w.bare else a_an(aen + " " + w.en)), "statement"
    if k == "poss":
        w = h.g.pick(h.g.choice(["SCHOOL_THING", "THING", "VEHICLE", "ANIMAL"], [6, 3, 2, 2]))
        if w.g in ANIMALS and w.g not in ("cat", "dog", "cow", "goat", "horse", "bunny", "parrot", "pigeon", "chicken", "duck"):
            raise Skip
        o = h.owner("i tm we")
        return o.of(w) + [w.g], S_(f"{o.en_poss} {w.en}"), "statement"
    if k == "poss_kin":
        w = h.g.pick("KIN")
        o = h.owner("i tm we")
        if o.pron == "we" and w.g in ("husband", "wife"):
            raise Skip
        return o.of(w) + [w.g], S_(f"{o.en_poss} {w.en}"), "statement"
    if k == "det":
        w = short_noun(h)
        d = h.g.choice([("it", "this", "these"), ("that", "that", "those")])
        return [d[0], w.g], S_(f"{d[2] if w.pl else d[1]} {w.en}"), "statement"
    if k == "det_person":
        w = h.g.pick("PERSON")
        d = h.g.choice([("it", "this"), ("that", "that")])
        return [d[0], w.g], S_(f"{d[1]} {w.en}"), "statement"
    if k == "num":
        n = h.g.pick("NUM")
        w = h.g.pick(h.g.choice(["SCHOOL_THING", "THING", "VEHICLE", "FRUIT", "VEG", "ANIMAL", "PERSON"], [6, 2, 2, 3, 2, 3, 3]))
        if w.bare and not w.pl:
            raise Skip
        return [n.g, w.g], S_(f"{n.en} {w.en if w.pl else plural(w.en, _IRR)}"), "statement"
    if k == "very":
        a = h.g.pick("ADJ_P")
        if a.en.startswith("a "):
            raise Skip
        return ["very", a.g], S_(f"very {a.en}"), "statement"
    if k == "not":
        a = h.g.pick("ADJ_P")
        if a.en.startswith("a "):
            raise Skip
        return [a.g, "not"], S_(f"not {a.en}"), "negative"
    w, c = h.place()
    p = h.g.choice([("in", "in"), ("from", "from")])
    if p[0] == "in":
        return [w.g, "in"], S_(h.in_place_en(w, c)), "statement"
    return [w.g, "from"], S_("from " + ("home" if w.g == "house" else (w.en if c != "PLACE" else w.the()))), "statement"


@T("short.noun_adj_no_is", 16)
def t_short_pred(h: H):
    """Two signs: noun + what it is like, with no "is" sign. NOT Urdu grammar (Urdu needs "hai"): a telegraphic
    short form asked for by the project so that short utterances are in the set."""
    k = h.g.choice(["person", "thing", "place", "subject"], [8, 6, 3, 1])
    if k == "person":
        s = bare_person(h)
        a = h.g.pick("ADJ_P")
        if a.en.startswith("a "):
            raise Skip
        return s.direct + [a.g], S_(f"{s.en} is {a.en}"), "statement"
    if k == "thing":
        w = short_noun(h)
        ag, aen = thing_adj(h, w)
        return [w.g, ag], S_(f"{w.the()} {'are' if w.pl else 'is'} {aen}"), "statement"
    if k == "place":
        w, c = h.place()
        a = h.g.pick("ADJ_PLACE")
        if c != "PLACE" and a.g in ("new", "shut", "near", "deserted", "good"):
            raise Skip
        if w.g in ("wedding", "meeting(noun)", "feast", "exhibition") or (a.g == "shut" and w.g in (
                "house", "village", "city", "river", "sea", "canal", "mountain", "jungle", "graveyard", "ground(land)", "bus-stop")):
            raise Skip
        head = "home" if w.g == "house" else (w.en if c != "PLACE" else w.the())
        return [w.g, a.g], S_(f"{head} {'are' if w.pl else 'is'} {a.en}"), "statement"
    sub = h.g.pick("SUBJECT")
    a = h.g.pick("ADJ_SUBJ")
    return [sub.g, a.g], S_(f"{sub.en} is {a.en}"), "statement"


@T("short.command2", 14)
def t_short_cmd(h: H):
    """Two signs: a short order."""
    p = h.pron("tm aap")
    t2 = p.p == "2t"
    k = h.g.choice(["go", "come", "look", "do", "give", "find", "adv"], [6, 4, 7, 3, 5, 1, 3])
    if k == "go":
        w, c = h.place()
        return [w.g, "jao" if t2 else "jaein"], S_(f"go {h.to_place_en(w, c)}"), "command"
    if k == "come":
        w = h.g.pick("PLACE")
        return [w.g, "aao" if t2 else "aaein"], S_(f"come {h.to_place_en(w, 'PLACE')}"), "command"
    if k == "look":
        w = h.g.pick("WATCH") if h.g.chance(0.3) else short_noun(h)
        if w.g in FOODISH:
            raise Skip
        return [w.g, "dekho" if t2 else "dekhein"], S_(f"look at {w.the()}"), "command"
    if k == "do":
        n = h.g.choice([x for x in DO_NOUNS if x[2] in ("good", "imp")])
        return [n[0], "kro" if t2 else "krein"], S_(n[1]), "command"
    if k == "give":
        w = h.g.pick(h.g.choice(["SCHOOL_THING", "THING", "FRUIT", "FOOD", "DRINK"], [6, 2, 2, 3, 2]))
        if w.g in ("tree", "plants", "gate(noun)", "closet", "chair", "desk", "bell", "story", "timetable", "calendar"):
            raise Skip
        return [w.g, "give"], S_(f"give {w.the()}"), "command"
    if k == "find":
        o = h.g.choice(OBJ_SETS["SEARCH"])
        return [o[0], "find"], S_(f"look for {o[1]}"), "command"
    a = h.g.choice([(["tomorrow"], "aao", "come tomorrow"), (["ab"], "jao", "go now"), (["again"], "kro", "do it again"),
                    (["here"], "dekho", "look here"), (["there"], "dekho", "look there"), (["there"], "jao", "go there"),
                    (["hurry"], "aao", "come quickly"), (["hurry"], "jao", "go quickly"), (["again"], "dekho", "look again"),
                    (["again"], "aao", "come again"), (["ab"], "dekho", "look now"), (["ab"], "kro", "do it now"),
                    (["right-now"], "jao", "go right now"), (["right-now"], "aao", "come right now"),
                    (["tomorrow"], "jao", "go tomorrow"), (["first"], "dekho", "look first"), (["hurry"], "kro", "do it quickly"),
                    (["focus"], "kro", "pay attention")])
    verb = a[1] if t2 else {"aao": "aaein", "jao": "jaein", "kro": "krein", "dekho": "dekhein"}[a[1]]
    return a[0] + [verb], S_(a[2]), "command"


@T("short.noun_verb2", 6)
def t_short_sv(h: H):
    """Two signs: who or what came / went, or a short question."""
    k = h.g.choice(["came", "went", "veh", "who", "when", "how", "what"], [5, 5, 2, 1, 3, 3, 1])
    if k in ("came", "went"):
        s = bare_person(h)
        return s.direct + [s.came() if k == "came" else s.went()], S_(f"{s.en} {'came' if k == 'came' else 'went'}"), "statement"
    if k == "veh":
        v = h.g.pick("VEHICLE")
        if v.g in ("fighter-jet", "tractor", "donkey-cart"):
            raise Skip
        f = v.gen == "f"
        if h.g.chance(0.5):
            return [v.g, "aaei(came)" if f else "aaia(came)"], S_(f"the {v.en} has come"), "statement"
        return [v.g, "gei" if f else "gia"], S_(f"the {v.en} has left"), "statement"
    if k == "who":
        o = h.g.choice([("aaia(came)", "who came"), ("gia", "who went")])
        return ["who", o[0]], Q_(o[1]), "question"
    if k == "when":
        e = h.g.pick("EVENT")
        if e.g in ("birthday", "salat"):
            raise Skip
        return [e.g, "when"], Q_(f"when is {e.the()}"), "question"
    if k == "how":
        if h.g.chance(0.5):
            s = bare_person(h)
            return s.direct + ["kesi" if s.gen == "f" else "kesa"], Q_(f"how is {s.en[0].lower() + s.en[1:] if s.en.startswith('The') else s.en}"), "question"
        w = h.g.choice([W("weather", "weather", "m"), W("examination", "exam", "m"), W("result", "result", "m"), W("movie", "film", "f"),
                        W("story", "story", "f"), W("duty", "job", "f"), W("wedding", "wedding", "f"), W("school", "school", "m"),
                        W("house", "house", "m"), W("work", "work", "m"), W("holiday", "holiday", "f"), W("feast", "feast", "f"),
                        W("meeting(noun)", "meeting", "f"), W("competition", "competition", "m"), W("drama", "drama", "m"),
                        W("book", "book", "f"), W("tea", "tea", "f"), W("hotel", "hotel", "m"), W("village", "village", "m")])
        return [w.g, "kesi" if w.gen == "f" else "kesa"], Q_(f"how is the {w.en}"), "question"
    d = h.g.choice([("it", "what", "what is this"), ("that", "what", "what is that"), ("that", "who", "who is that"), ("it", "who", "who is this")])
    return [d[0], d[1]], Q_(d[2]), "question"


@T("short.three", 30)
def t_short3(h: H):
    """Three signs: one-sign subject + two more."""
    k = h.g.choice(["person_adj", "thing_adj", "went", "go_cmd", "give_me", "dont", "you_do", "when_is", "how_is", "dont_go",
                    "came_from", "look_this"], [8, 6, 8, 3, 4, 3, 2, 1, 2, 2, 0, 3])
    if k == "person_adj":
        s = bare_person(h) if h.g.chance(0.6) else h.pron()
        a = h.g.pick("ADJ_P")
        if a.en.startswith("a "):
            raise Skip
        v = h.g.choice(["is", "was", "very"], [6, 3, 0])
        if v == "is":
            return s.direct + [a.g, s.cop()], S_(f"{s.en} {s.be()} {a.en}"), "statement"
        return s.direct + [a.g, s.was()], S_(f"{s.en} {s.was_en()} {a.en}"), "statement"
    if k == "thing_adj":
        w = short_noun(h)
        ag, aen = thing_adj(h, w)
        if h.g.chance(0.3):
            return [w.g, ag, "thi" if w.gen == "f" else ("thy" if w.pl else "tha")], S_(f"{w.the()} {'were' if w.pl else 'was'} {aen}"), "statement"
        return [w.g, ag, "are" if w.pl else "is"], S_(f"{w.the()} {'are' if w.pl else 'is'} {aen}"), "statement"
    if k == "went":
        s = bare_person(h) if h.g.chance(0.6) else h.pron()
        w, c = h.place()
        return s.direct + [w.g, s.went()], S_(f"{s.en} went {h.to_place_en(w, c)}"), "statement"
    if k == "go_cmd":
        p = h.pron("tm aap")
        w, c = h.place()
        return p.direct + [w.g, "jao" if p.p == "2t" else "jaein"], S_(f"go {h.to_place_en(w, c)}"), "command"
    if k == "give_me":
        r = h.g.choice([(["me"], "me"), (["us(we)"], "us")], [3, 1])
        w = h.g.pick(h.g.choice(["SCHOOL_THING", "THING", "FRUIT", "FOOD", "DRINK"], [6, 2, 2, 3, 2]))
        if w.g in ("tree", "plants", "gate(noun)", "closet", "chair", "desk", "bell", "story", "timetable", "calendar", "apple"):
            raise Skip      # "apple" is left out: the real test sentence is "me 1 apple give"
        return r[0] + [w.g, "give"], S_(f"give {r[1]} {('some ' + w.en) if (w.bare and not w.pl) else w.a()}"), "command"
    if k == "dont":
        p = h.pron("tm aap")
        n = h.g.choice([x for x in DO_NOUNS if x[2] in ("bad", "badimp")])
        return [n[0], "not", "kro" if p.p == "2t" else "krein"], S_(f"do not {n[1]}"), "command"
    if k == "you_do":
        p = h.pron("tm aap")
        n = h.g.choice([x for x in DO_NOUNS if x[2] in ("good", "imp")])
        return p.direct + [n[0], "kro" if p.p == "2t" else "krein"], S_(n[1]), "command"
    if k == "when_is":
        e = h.g.pick("EVENT")
        if e.g in ("birthday", "salat"):
            raise Skip
        return [e.g, "when", "is"], Q_(f"when is {e.the()}"), "question"
    if k == "how_is":
        s = bare_person(h)
        return s.direct + ["kesi" if s.gen == "f" else "kesa", "is"], Q_(f"how is {s.en[0].lower() + s.en[1:] if s.en.startswith('The') else s.en}"), "question"
    if k == "dont_go":
        p = h.pron("tm aap")
        w, c = h.place()
        return [w.g, "not", "jao" if p.p == "2t" else "jaein"], S_(f"do not go {h.to_place_en(w, c)}"), "command"
    p = h.pron("tm aap")
    w = short_noun(h)
    if w.g in FOODISH:
        raise Skip
    d = h.g.choice([("it", "this", "these"), ("that", "that", "those")])
    return [d[0], w.g, "dekho" if p.p == "2t" else "dekhein"], S_(f"look at {d[2] if w.pl else d[1]} {w.en}"), "command"


# ------------------------------------------------------------------------------------------------ the writer
def hfad_vocabulary(root: Path = ROOT, ban: sc.BanList | None = None) -> list[str]:
    """The stage A vocabulary: every gloss of hfad_index.csv except the sentence entries."""
    ban = ban or sc.BanList(root)
    with open(root / "data" / "manifests" / "hfad_index.csv", encoding="utf-8", newline="") as f:
        glosses = [r["gloss"] for r in csv.DictReader(f)]
    return [g for g in glosses if g not in ban.hfad_sentence_labels]


SELF_QUESTIONS = ("Am I ", "Do I ", "Will I ", "Did I ", "Was I ", "Have I ", "Are we ", "Do we ", "Did we ")
ORD = {"two": "2nd", "three": "3rd", "four": "4th", "five": "5th", "six": "6th", "seven": "7th", "eight": "8th", "nine": "9th",
       "ten": "10th"}


def make_record(name: str, toks: list[str], en: str, kind: str) -> dict:
    return {"lemmas": toks, "english": en, "template": name, "kind": kind, "style": "hfad_signed_urdu"}


_GLOSS_CACHE: list[str] = []


def _index_glosses() -> list[str]:
    if not _GLOSS_CACHE:
        with open(ROOT / "data" / "manifests" / "hfad_index.csv", encoding="utf-8", newline="") as f:
            _GLOSS_CACHE.extend(r["gloss"] for r in csv.DictReader(f))
    return _GLOSS_CACHE


# share of the sentences wanted at each length (2 to 8 signs)
LENGTH_SHARES = {2: 0.125, 3: 0.155, 4: 0.16, 5: 0.16, 6: 0.15, 7: 0.135, 8: 0.115}


def allowed(name: str, toks: list[str], en: str, kind: str, vocab: set[str], unknown=None) -> bool:
    bad = [t for t in toks if t not in vocab]
    if bad:
        if unknown is not None:
            unknown.update(bad)
        return False
    if name != "letters.this_is" and any("handed-letter" in t for t in toks):
        return False        # a letter sign is never used as a word (day, city, number)
    if kind == "question" and en.startswith(SELF_QUESTIONS):
        return False        # "Am I thirsty?", "Did we go ...?": yes / no questions about oneself are left out
    return True


def _raw_stream(h: H, vocab: set[str], templates, unknown=None):
    names = [t[0] for t in templates]
    wts = [t[1] for t in templates]
    fns = {t[0]: t[2] for t in templates}
    while True:
        h.g.begin()
        name = h.g.choice(names, wts)
        try:
            toks, en, kind = fns[name](h)
        except Skip:
            continue
        if allowed(name, toks, en, kind, vocab, unknown):
            yield make_record(name, toks, " ".join(en.split()), kind)


def iter_sentences(seed: int | str = 0, vocabulary: set[str] | None = None, templates=None, unknown=None,
                   length_shares: dict[int, float] | None = LENGTH_SHARES):
    """Endless stream of sentence records (repeats possible; nothing is kept in memory). Tokens outside
    `vocabulary` (default: the stage A vocabulary) never appear. With `length_shares` the stream is thinned so
    that the lengths come out in those shares (measured first on 30,000 trial sentences); None = as generated."""
    vocab = set(vocabulary) if vocabulary is not None else set(hfad_vocabulary())
    tpl = templates or TEMPLATES
    keep: dict[int, float] = {}
    if length_shares:
        from collections import Counter
        nat: Counter = Counter()
        scout = _raw_stream(H(f"{seed}-lengths"), vocab, tpl)
        for _ in range(30000):
            nat[len(next(scout)["lemmas"])] += 1
        ratio = {n: length_shares[n] / (nat[n] / 30000) for n in length_shares if nat[n]}
        top = max(ratio.values())
        keep = {n: r / top for n, r in ratio.items()}
    h = H(seed)
    coin = sc.random.Random(f"{seed}-thin")
    for rec in _raw_stream(h, vocab, tpl, unknown):
        if keep and coin.random() >= keep.get(len(rec["lemmas"]), 0.0):
            continue
        if not keep and not (2 <= len(rec["lemmas"]) <= 8):
            continue        # without length shares: still only 2 to 8 signs
        yield rec


def iter_coverage(seed: int | str = 0, vocabulary: set[str] | None = None, per_item: int = 6, tries: int = 60):
    """Sentences that put every word of every class into the templates that can take it (`per_item` tries to
    get a sentence per word and template). Run before the free stream so that rare signs are not left out."""
    vocab = set(vocabulary) if vocabulary is not None else set(hfad_vocabulary())
    scout = H(f"{seed}-scout")
    uses: dict[str, list[str]] = {}
    for name, _w, fn in TEMPLATES:
        seen = set()
        for _ in range(300):
            scout.g.begin()
            try:
                fn(scout)
            except Skip:
                pass
            seen.update(scout.g.picked)
        for c in seen:
            uses.setdefault(c, []).append(name)
    fns = {t[0]: t[2] for t in TEMPLATES}
    h = H(f"{seed}-coverage")
    for cls in sorted(uses):
        for item in h.g.classes[cls].items:
            got = 0
            for k in range(tries):
                if got >= per_item:
                    break
                name = uses[cls][k % len(uses[cls])]
                h.g.begin()
                h.g.force = (cls, item)
                try:
                    toks, en, kind = fns[name](h)
                except Skip:
                    continue
                finally:
                    h.g.force = None
                if item.g not in toks or not allowed(name, toks, en, kind, vocab):
                    continue
                got += 1
                yield make_record(name, toks, " ".join(en.split()), kind)


def capacity(seed: int = 12345, samples: int = 4000) -> dict[str, float]:
    """Rough number of different sentences per template (see sent_common.Gen)."""
    out = {}
    vocab = set(hfad_vocabulary())
    for name, _w, fn in TEMPLATES:
        h = H(f"{seed}-{name}")
        h.g.uniform = True
        tot = 0.0
        for _ in range(samples):
            h.g.begin()
            try:
                toks, en, kind = fn(h)
            except Skip:
                continue
            if allowed(name, toks, en, kind, vocab):
                tot += h.g.space
        out[name] = tot / samples
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "data" / "sentences" / "psl_sentences_hfad_v0.jsonl"))
    ap.add_argument("--max-tries", type=int, default=0)
    ap.add_argument("--max-len", type=int, default=8)
    args = ap.parse_args(argv)
    ban = sc.BanList(ROOT)
    vocab = hfad_vocabulary(ROOT, ban)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    watch = {r["id"]: tuple(r["signs"]) for r in ban.rows if r["signs"]}
    sink = sc.SentenceSink(out, ban, watch=watch, min_len=2, max_len=args.max_len)
    tries, max_tries = 0, args.max_tries or args.n * 60
    from collections import Counter
    unknown: Counter = Counter()
    n_cov = 0
    for rec in iter_coverage(args.seed, set(vocab)):
        n_cov += sink.add(rec)
    # hard cap per length, so that the file has the wanted length table
    cap_len = {n: int(round(s * args.n)) + 1 for n, s in LENGTH_SHARES.items()}
    over_cap = 0
    for rec in iter_sentences(args.seed, set(vocab), unknown=unknown):
        tries += 1
        n_len = len(rec["lemmas"])
        if sink.by_len[n_len] >= cap_len.get(n_len, 0):
            over_cap += 1
        else:
            sink.add(rec)
        if sink.n >= args.n or tries >= max_tries:
            break
    sink.close()
    st = sink.stats()
    used = set(sink.tokens)
    cap_est = capacity()
    st.update({
        "file": out.name, "seed": args.seed, "sentences_from_the_coverage_pass": n_cov, "candidates_drawn": tries,
        "length_shares_wanted": {str(k): v for k, v in LENGTH_SHARES.items()}, "skipped_because_length_full": over_cap,
        "by_length_share": {str(k): round(v / max(1, sink.n), 4) for k, v in sorted(sink.by_len.items())},
        "vocabulary": "HFAD single signs: hfad_index.csv minus the sentence entries of pk-sentence-mapping.json",
        "vocabulary_size": len(vocab), "tokens_not_in_vocabulary_seen_and_dropped": dict(unknown), "signs_used": len(used), "signs_never_used": sorted(set(vocab) - used),
        "capacity_estimate_by_template": {k: round(v) for k, v in sorted(cap_est.items(), key=lambda x: -x[1])},
        "capacity_estimate_total": round(sum(cap_est.values())),
        "tokens_in_fewer_than_5_sentences": sorted(k for k, v in sink.sent_with.items() if v < 5),
    })
    with open(out.with_name(out.stem + "_stats.json"), "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=1)
    print(f"wrote {sink.n} sentences ({tries} candidates, {sink.dups} repeats, removed {dict(sink.removed)})")
    print(f"signs used {len(used)} of {len(vocab)}; capacity estimate {st['capacity_estimate_total']:.3g}; unknown tokens {dict(unknown)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
