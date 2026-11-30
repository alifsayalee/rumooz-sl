r"""Sentence writer for ALL usable PSL words (psl.org.pk dictionary + HFAD signs): lemma sequences in sign order.

    .venv\Scripts\python -I scripts\psl_sent\sentences.py --n 1000000 --seed 0

Each line of data/sentences/psl_sentences_v0.jsonl:
    id, lemmas (what a recogniser must output), english, template, kind (statement / question / command /
    negative), style ("bare" or "hfad"), length

Word order (ASSUMPTIONS, nobody on the team is PSL-fluent; see results/psl_sent/sentences_report.md):
    Urdu-like: [time] subject [place / companion] object verb; adjective and number before the noun;
    `not` just before the verb (Urdu) in 80 % of the negatives and after it in 20 % (template name ends
    in ".neg_after"); question word just before the verb (Urdu) in 70 % and at the end in 30 % (".wh_last").
Function words (switch --function-words, default "mixed" with --hfad-share 0.25):
    "bare"  no copula, no possessive particle, no tense auxiliary: `i school go`, `mine mother tea make`
    "hfad"  signed-Urdu style with the HFAD function signs: is / am / are at the end of "X is Y" clauses,
            ga / gi / gy after a future verb, tha / thi / thy after a past verb, ka / ki / ky after a noun owner
The word classes and verb frames are hand-written in sent_lexicon.py and below (FRAMES): world knowledge,
not PSL knowledge. A word we have no sign for ("?word" in the lexicon) blocks its sentence; blocked
sentences are counted per word for the recording list.

Streaming use (training on the fly):  for rec in iter_sentences(seed, vocabulary=None): ...
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sent_common as sc  # noqa: E402
import sent_lexicon as lx  # noqa: E402
import sent_vocab as sv  # noqa: E402
from sent_common import Skip, a_an, cap, plural, v3, vpast  # noqa: E402

ROOT = sc.ROOT

# ------------------------------------------------------------------------------------------------ more classes
EXTRA_CLASSES = {
    "LOSABLE": """key*5; pen*4; pencil*3; book*4; bag*3; wallet*3; money*4; mobile phone*5; watch*2; glasses*3;
        umbrella*2; notebook*2; ticket*2; passport; identity card*2; ring; eraser; sharpener; ball*2; handkerchief;
        purse*2; cap; tiffin; water bottle; calculator; laptop; camera; homework*2; school books""",
    "BREAKABLE": """glass@kitchen*4; cup*4; mirror*2; bottle*2; vase; pencil*2; watch; mobile phone*2; glasses*2; jug; bowl;
        dish; mug; jar; saucer; light bulb; lamp; ruler; egg*2; lock; pot; chair; toys*2; ?window*3; ?plate*3""",
    "CLIMBABLE": "tree*5; mountain*4; stairs*4; ladder*3; hill*2; wall*2; roof*2; rope",
    "OPENABLE": "door*6; book*5; bag*3; gate*2; shop*2; bottle*2; cupboard; closet; lock; umbrella; notebook*2; laptop; tap; refrigerator; ?window*5; ?box*2",
    "MAKEABLE": "tea*6; breakfast*3; lunch*2; dinner*3; roti*4; cake*3; kite*2; salad*2; sandwich*2; juice*2; omelette*2; paratha*2; coffee*2; soup; lassi; biryani*2; chart; ?food*4",
    "COOKABLE": "rice*5; biryani*4; chicken*3; fish*3; egg*3; lentils*2; curry*2; pulao*2; korma; soup*2; mutton; beef; vegetables*3; potato*2; spinach; saag; kheer; pasta; noodles; ?food*5; ?meat*2",
    "SENDABLE": "letter*4; message*4; e mail*4; gift*3; money*3; invitation; greeting card; package; photo*2; application*2; report; flower",
    "WASHABLE": "clothes*5; hand*4; face*3; car*2; dish*2; cup; shirt*2; socks; hair*2; foot; school uniform; towel; bedsheet; fruit*2; vegetables*2; ?plate*2",
    "GROWABLE": "wheat*4; rice*3; crops*3; vegetables*3; flower*3; tree*2; corn; sugar cane; tomato; potato; onion; mango; barley; herb; grass",
    "BUILDABLE": "house*5; bridge*3; wall*3; school*2; hospital*2; road*2; mosque*2; factory; canal; stadium; college; library",
    "CATCHABLE": "ball*5; fish*3; bus*3; train*2; thief*2; butterfly*2; kite; rabbit; hen",
    "PAYABLE": "bills*3; tax*2; fine; money*3; loan; salary; debt; ?fee*4; ?rent*2",
    "WINNABLE": "match game*5; race*3; competition*3; medal*2; gold medal*2; trophy*2; game*2; world cup; championship; first place*0; scholarship",
    "JOINABLE": "class*3; club*2; army*2; academy; gym; course*2; college; university; school*2; party; navy; air force",
    "ATTENDABLE": "class*4; meeting*3; seminar; wedding*3; party*2; funeral; interview; school*2; concert; exhibition; ?lesson*2",
    "CELEBRATE": "birthday*5; eid ul fitr*4; eid ul adha*3; independence day*3; festival; anniversary; victory; wedding*2; holiday",
    "SUBMITTABLE": "homework*4; assignment*3; application*2; form*0; report*2; project*2; file",
    "STARTABLE": "homework*4; work*4; assignment*2; project*2; class*2; game*2; examination@classroom; course; book; job*2; journey",
    "STEALABLE": "money*5; car*2; mobile phone*3; wallet*2; purse*2; bicycle*2; gold; watch; necklace; motorcycle; bag",
    "PRINTABLE": "page*3; document; word document; photo*2; report*2; assignment; certificate; letter; ticket; e mail",
    "TYPEABLE": "letter*3; e mail*3; report*2; name*2; password; message*2; sentence@grammar; paragraph",
    "LOADABLE": "file*3; video*3; photo*3; software*2; computer game*2; movie*2; app store*0; document; data",
    "ERASABLE": "blackboard*4; whiteboard*4; word*2; line; drawing; answer noun; sentence@grammar",
    "FOLDABLE": "paper*3; clothes*3; blanket*2; bedsheet*2; shirt*2; towel; handkerchief; newspaper",
    "HANGABLE": "clothes*3; picture frame*2; coat*2; towel*2; curtains; calendar*2; wall clock*2; bag; photo*2",
    "FILLABLE": "bucket*3; bottle*4; water glass*2; jug*2; cup*2; kettle; water bottle*2; glass@kitchen*3; pot",
    "LIFTABLE": "bag*4; chair*3; desk*2; suitcase*2; bucket*2; stone; luggage; baby*2; ?box*3; ?table*2",
    "FEEDABLE": "baby*4; cat*3; dog*3; hen*2; bird*2; cow*2; goat*2; fish*2; pigeon*2; parrot; horse; rabbit",
    "PUSHABLE": "door*4; chair*2; desk; trolley; car*2; shopping cart; stroller; wheelchair; swing*0; gate",
    "SWEEPABLE": "classroom*3; courtyard*2; kitchen*2; house*3; stairs; street; roof; ?room*4; ?floor*4",
    "KNOWABLE": "answer noun*5; name*3; address*3; password; date; time*3; telephone number; mobile number; ?way*3; ?truth*2",
    "MEASURABLE": "length*2; height*2; cloth*2; wall; temperature*2; weight*2; distance; area; angle; speed",
    "CHECKABLE": "homework*4; notebook*3; answer noun*2; eye*2; pulse; blood pressure*2; temperature*2; ticket*2; passport; bag; e mail; report",
    "PLANNABLE": "journey*2; party*3; wedding*2; holiday*3; project*2; meeting*2; ?trip*3; ?picnic*3",
    "PREPARABLE": "lunch*3; dinner*3; breakfast*3; tea*3; presentation*2; report*2; examination@classroom*3; assignment; chart; salad",
    "DECORABLE": "house*4; classroom*3; stage; hall; cake*2; tree; school; car; ?room*4",
    "COUNTABLE_N": "money*5; book*2; star*2; sheep; pencil; chair*2; student*3; egg",
    "FEEL_REASON": "sick*5; tired*5; busy*4; ill*2; unwell*2; sad*2; late*2; hungry*2",
    "ANIMAL_SOUND_ROAR": "lion*3; tiger*2; bear; leopard",
}

# ------------------------------------------------------------------------------------------------ verb frames
# verb key | English | object class (or "" = no object) | article (a / the / pl / bare) | weight | flags
# flags: L = "like to ..." makes sense, I = usable as an order, P = optional place ("in the PLACE") from the
#        class named after "P:", X = no "want to", S:<class> = only these subjects (class of person nouns)
FRAMES = """
eat | eat | FOOD_ANY | a | 12 | I
drink | drink | DRINK | bare | 9 | I
cook | cook | COOKABLE | bare | 5 | L I P:ROOM_KITCHEN
bake | bake | BAKEABLE | a | 1 | L
boil | boil | BOILABLE | bare | 1 | I
fry verb | fry | FRYABLE | bare | 1 | I
chop | chop | VEG | pl | 1 | I
buy | buy | BUYABLE | a | 9 | P:SHOP
sell | sell | BUYABLE | pl | 3 | X S:SELLER
want | want | WANTABLE | a | 6 | X W
need | need | NEEDABLE | a | 6 | X W
like | like | LIKEABLE | pl | 9 | X W
bring | bring | PORTABLE | the | 4 | I
take | take | PORTABLE | the | 3 | I
carry | carry | LIFTABLE | the | 1.5 | I
lift | lift | LIFTABLE | the | 1 | I
send | send | SENDABLE | a | 2 |
read | read | READABLE | the | 9 | L I P:READ_PLACE
write | write | WRITABLE | a | 8 | L I
draw | draw | DRAWABLE | a | 4 | L I
learn | learn | SUBJECT | bare | 8 | L I P:LEARN_PLACE
study | study | SUBJECT | bare | 6 | L I P:LEARN_PLACE
understand | understand | SUBJECT | bare | 4 | X
remember | remember | KNOWABLE | the | 2 | X I
forget | forget | LOSABLE | the | 3 | X
know | know | KNOWABLE | the | 3 | X W
lose | lose | LOSABLE | the | 3 | X
find | find | LOSABLE | the | 3 | I
search | look for | LOSABLE | the | 3 | I
speak | speak | LANGUAGE | bare | 5 | L I
play game | play | SPORT | bare | 10 | L I P:PLAY_PLACE
see | watch | WATCHABLE | a | 6 | L I
see | see | SEEABLE | a | 4 | X
wear | wear | CLOTHES | a | 6 | I
use | use | USABLE | a | 4 | I
fix | fix | FIXABLE | the | 2 | I
repair | repair | FIXABLE | the | 1.5 | I
ride | ride | RIDEABLE | a | 3 | L I
catch | catch | CATCHABLE | the | 2 | I
kick | kick | KICKABLE | the | 1 | I
climb | climb | CLIMBABLE | the | 2 | L I
pay | pay | PAYABLE | the | 2 | I
count | count | COUNTABLE_N | pl | 1.5 | I
break | break | BREAKABLE | the | 2 | X
push | push | PUSHABLE | the | 1 | I
pull | pull | PUSHABLE | the | 1 | I
feed | feed | FEEDABLE | the | 2 | I
grow plant | grow | GROWABLE | bare | 2 | S:GROWER
build | build | BUILDABLE | a | 2 | S:BUILDER
make | make | MAKEABLE | bare | 6 | I
sew | sew | SEWABLE | a | 1.5 | S:SEWER
print | print | PRINTABLE | the | 1.5 | I
copy | copy | COPYABLE | the | 1.5 | I
type | type | TYPEABLE | a | 1.5 | I
download | download | LOADABLE | the | 1.5 | I
upload | upload | LOADABLE | the | 1 | I
erase | erase | ERASABLE | the | 1.5 | I
fold | fold | FOLDABLE | the | 1 | I
hang | hang | HANGABLE | the | 1 | I
fill liquid | fill | FILLABLE | the | 1.5 | I
weigh | weigh | WEIGHABLE | the | 0.7 | I
measure | measure | MEASURABLE | the | 1 | I
check | check | CHECKABLE | the | 2.5 | I
repeat | repeat | REPEATABLE | the | 1.5 | I
answer | answer | ANSWERABLE | the | 2 | I
submit | submit | SUBMITTABLE | the | 2 | I
finish | finish | STARTABLE | the | 4 | I
start | start | STARTABLE | the | 3 | I
begin | begin | STARTABLE | the | 1 | I
continue | continue | STARTABLE | the | 1 | I
win | win | WINNABLE | the | 3 | X
join | join | JOINABLE | the | 1.5 |
attend | attend | ATTENDABLE | the | 2 |
celebrate | celebrate | CELEBRATE | bare | 3 | L
receive | receive | SENDABLE | a | 1.5 | X
steal | steal | STEALABLE | the | 1 | X S:BAD_PERSON
plan | plan | PLANNABLE | a | 1.5 |
prepare | prepare | PREPARABLE | the | 2 | I
decorate | decorate | DECORABLE | the | 1.5 | I
sweep | sweep | SWEEPABLE | the | 1.5 | I
dig | dig | DIGGABLE | a | 0.7 | S:DIGGER
harvest | harvest | GROWABLE | the | 1 | S:GROWER
park@verbs | park | PARKABLE | the | 1 | I
discuss | discuss | SUBJECT | bare | 1 |
explain | explain | SUBJECT | bare | 4 | S:TEACHER I
research | research | SUBJECT | bare | 0.7 |
wash clothes | wash clothes | | | 2 | L I
wash dishes | wash the dishes | | | 2 | L I
sleep | sleep | | | 6 | L I P:SLEEP_PLACE
wake up | wake up | | | 3 | I
get up | get up | | | 2 | I
sit | sit | | | 4 | I P:SIT_PLACE
stand | stand | | | 2 | I
walk | walk | | | 4 | L I P:WALK_PLACE
run | run | | | 4 | L I P:WALK_PLACE
jump | jump | | | 2 | L I
dance | dance | | | 3 | L I
sing | sing | | | 3 | L I
laugh | laugh | | | 3 | I
cry | cry | | | 3 | X I
smile | smile | | | 2 | I
pray | pray | | | 3 | L I P:PRAY_PLACE
rest | rest | | | 3 | L I
work | work | | | 6 | L I P:WORK_PLACE
swim | swim | | | 3 | L I P:SWIM_PLACE
jog | jog | | | 1 | L I P:WALK_PLACE
wait | wait | | | 3 | I P:WAIT_PLACE
travel | travel | | | 2 | L
yawn | yawn | | | 0.7 | X
shiver | shiver | | | 0.5 | X
fall | fall | | | 1 | X
stay | stay | | | 2 | I P:STAY_PLACE
lie down | lie down | | | 1 | I
kneel | kneel | | | 0.4 | I
clap | clap | | | 1.5 | I
cheer | cheer | | | 0.7 | I
scream | scream | | | 1 | X I
argue | argue | | | 1 | X I
fight | fight | | | 2 | X I
chat | chat | | | 1.5 | L I
talk | talk | | | 3 | L I
gossip | gossip | | | 0.7 | X I
complain | complain | | | 1.5 | X I
worry | worry | | | 2 | X I
think | think | | | 2 | I
dream | dream | | | 1 | X
breathe | breathe | | | 0.7 | I
exercise | exercise | | | 3 | L I
hurry | hurry | | | 1 | I
hide | hide | | | 1.5 | I
cheat | cheat | | | 1 | X I
participate | take part | | | 1 | L
compete | compete | | | 0.7 |
concentrate | concentrate | | | 1.5 | I
behave | behave well | | | 1 | I
march@verbs | march | | | 0.5 | S:SOLDIER
dive | dive | | | 0.5 | L
crawl | crawl | | | 0.5 | S:BABY
bleed | bleed | | | 0.3 | X
blink | blink | | | 0.3 |
nod | nod | | | 0.3 |
sneak | sneak | | | 0.2 | X
beg | beg | | | 0.5 | X S:BEGGAR
"""

FRAME_CLASSES = {
    "FOOD_ANY": ("union", ["FRUIT", "VEG", "DISH"], [3, 2, 6]),
    "BAKEABLE": "cake*5; bread*4; cookie*2; cupcake; pizza*2; biscuit*2; naan; pastry",
    "BOILABLE": "egg*5; water*5; milk*4; potato*3; rice*2; corn; tea",
    "FRYABLE": "egg*5; fish*4; potato*3; chips*2; samosa*2; pakoray*2; chicken*2; onion",
    "BUYABLE": ("union", ["FRUIT", "VEG", "DISH", "CLOTHES", "CLASS_THING", "DEVICE", "HOUSE_THING"], [4, 3, 2, 5, 5, 2, 2]),
    "WANTABLE": ("union", ["FRUIT", "DISH", "DRINK", "CLOTHES", "CLASS_THING", "DEVICE", "HOUSE_THING", "PET"], [2, 4, 3, 2, 3, 2, 2, 1]),
    "NEEDABLE": ("union", ["CLASS_THING", "HOUSE_THING", "MED_THING", "DEVICE", "CLOTHES", "KITCHEN_TOOL", "TOOL", "DRINK"], [5, 3, 2, 1.5, 1.5, 1, 1, 1]),
    "LIKEABLE": ("union", ["FRUIT", "DISH", "DRINK", "PET", "ZOO_ANIMAL", "SPORT", "SUBJECT", "COLOR"], [4, 5, 2, 2, 2, 3, 3, 1]),
    "PORTABLE": ("union", ["CLASS_THING", "KITCHEN_TOOL", "LOSABLE"], [5, 2, 3]),
    "SEEABLE": ("union", ["ZOO_ANIMAL", "BIRD", "LANDMARK", "VEHICLE"], [4, 2, 2, 1]),
    "USABLE": ("union", ["DEVICE", "CLASS_THING", "TOOL", "KITCHEN_TOOL"], [5, 4, 0.5, 1]),
    "FIXABLE": ("union", ["DEVICE", "VEHICLE"], [3, 2]),
    "KICKABLE": "ball*5; football*4",
    "SEWABLE": "clothes*4; shirt*3; dress@clothes-accessories*2; button*2; frock*2; kameez*2; shalwar kameez*2; school uniform",
    "COPYABLE": "homework*3; file*2; page*2; answer noun*2; sentence@grammar*2; paragraph; word",
    "WEIGHABLE": "sugar*2; rice*2; flour*2; vegetables*2; fruit*2; potato; onion; mango; tomato",
    "REPEATABLE": "word*3; sentence@grammar*3; question*2; answer noun*2; name",
    "ANSWERABLE": "question*5; telephone; e mail; letter",
    "DIGGABLE": "hole*3; canal; grave",
    "PARKABLE": "car*4; motorcycle*3; bicycle*2; bus; van",
    "SELLER": "shopkeeper*6; hawker; trader",
    "GROWER": "farmer*6; gardener*2",
    "BUILDER": "laborer*3; mason*2; engineer*2; worker*2",
    "SEWER": "tailor*5; mother*3; dressmaker; grandmother paternal",
    "DIGGER": "farmer*2; laborer*3; worker",
    "TEACHER": "teacher*8; professor; tutor; instructor",
    "SOLDIER": "soldier*3",
    "BABY": "baby*3",
    "BEGGAR": "beggar*3",
    "ROOM_KITCHEN": "kitchen*5",
    "SHOP": "market*5; shop*4; supermarket; mall; general store",
    "READ_PLACE": "library*4; classroom*3; house*2; school*2; garden",
    "LEARN_PLACE": "school*5; college*2; university*2; academy; classroom*2; house; library",
    "PLAY_PLACE": "playground*5; park@buildings-places*4; school*3; street*2; garden*2; stadium; house; gymnasium",
    "SLEEP_PLACE": "bedroom*3; house*2; hostel; hotel",
    "SIT_PLACE": "classroom*3; garden*2; park@buildings-places*2; bus; library; office",
    "WALK_PLACE": "park@buildings-places*5; garden*3; playground*3; street*2; beach; village; stadium",
    "PRAY_PLACE": "mosque*6; house*2",
    "WORK_PLACE": "office*5; factory*3; hospital*3; bank*2; school*3; shop*2; farm*2; hotel; restaurant; garden; kitchen",
    "SWIM_PLACE": "river*3; swimming pool*4; sea*2; canal*2; lake; pond",
    "WAIT_PLACE": "bus stop*4; train station*2; airport*2; hospital; school; clinic; gate",
    "STAY_PLACE": "house*5; hotel*3; hostel*2; village*2; hospital",
}

PROF_PLACE = {"teacher": "school", "doctor": "hospital", "nurse": "hospital", "engineer": "factory", "farmer": "farm",
              "police officer": "police station", "pilot": "airport", "shopkeeper": "shop", "tailor": "tailor shop",
              "lawyer": "courthouse", "judge": "courthouse", "scientist": "laboratory", "chef": "restaurant",
              "waiter": "restaurant", "dentist": "clinic", "mechanic": "repair shop", "banker": "bank", "cashier": "bank",
              "clerk": "office", "manager": "office", "professor": "university", "principal": "school", "surgeon": "hospital",
              "pharmacist": "pharmacy", "librarian": "library", "baker": "bakery", "butcher": "butcher shop",
              "gardener": "garden", "secretary": "office", "accountant": "office", "laborer": "factory", "worker": "factory",
              "soldier": "army", "student": "school", "firefighter": "fire station", "postman": "post office",
              "janitor": "school", "guard": "gate", "programmer": "office", "journalist": "office", "maid": "house",
              "veterinarian": "clinic", "sweeper": "street", "weaver": "factory", "technician": "laboratory"}
ANIMAL_FACTS = [  # animal, what it eats (key, English), where it lives (key, English)
    ("cow", ("grass", "grass"), ("farm", "on the farm")), ("goat", ("grass", "grass"), ("farm", "on the farm")),
    ("horse", ("grass", "grass"), ("stable", "in the stable")), ("cat", ("milk", "milk"), ("house", "in the house")),
    ("dog", ("bone", "bones"), ("house", "in the house")), ("monkey", ("banana", "bananas"), ("tree", "in trees")),
    ("rabbit", ("carrot", "carrots"), ("field", "in the fields")), ("lion", ("mutton", "meat"), ("jungle", "in the jungle")),
    ("tiger", ("mutton", "meat"), ("jungle", "in the jungle")), ("elephant", ("sugar cane", "sugar cane"), ("jungle", "in the jungle")),
    ("fish", ("insect", "insects"), ("river", "in the river")), ("camel", ("grass", "grass"), ("desert", "in the desert")),
    ("bird", ("seed", "seeds"), ("nest", "in a nest")), ("sparrow", ("seed", "seeds"), ("tree", "in trees")),
    ("parrot", ("fruit", "fruit"), ("cage", "in a cage")), ("hen", ("seed", "seeds"), ("coop", "in a coop")),
    ("buffalo", ("grass", "grass"), ("farm", "on the farm")), ("sheep", ("grass", "grass"), ("farm", "on the farm")),
    ("frog", ("insect", "insects"), ("pond", "in the pond")), ("crocodile", ("fish", "fish"), ("river", "in the river")),
    ("bear", ("honey", "honey"), ("jungle", "in the jungle")), ("giraffe", ("leaf", "leaves"), ("jungle", "in the jungle")),
    ("deer", ("grass", "grass"), ("jungle", "in the jungle")), ("duck", ("fish", "fish"), ("pond", "in the pond")),
    ("squirrel", ("nut@flowers-plants-trees", "nuts"), ("tree", "in trees")), ("shark", ("fish", "fish"), ("sea", "in the sea")),
    ("whale", ("fish", "fish"), ("sea", "in the sea")), ("bee", ("nectar", "nectar"), ("beehive", "in a beehive")),
    ("donkey", ("grass", "grass"), ("village", "in the village")), ("markhor", ("grass", "grass"), ("mountain", "in the mountains")),
]
THING_COLOR = [("sky", "blue"), ("grass", "green"), ("milk", "white"), ("coal", "black"), ("banana", "yellow"), ("apple", "red"),
               ("leaf", "green"), ("blood", "red"), ("sun", "yellow"), ("cloud", "white"), ("crow", "black"), ("tomato", "red"),
               ("lemon", "yellow"), ("carrot", "orange@colors"), ("rose", "red"), ("tree", "green"), ("tooth", "white"),
               ("blackboard", "black"), ("parrot", "green"), ("sea", "blue"), ("strawberry", "red"), ("mango", "yellow")]
CITY_PROVINCE = {"lahore": "punjab", "multan": "punjab", "rawalpindi": "punjab", "faisalabad": "punjab", "gujranwala": "punjab",
                 "sialkot": "punjab", "sargodha": "punjab", "bahawalpur": "punjab", "karachi": "sindh", "hyderabad": "sindh",
                 "sukkur": "sindh", "larkana": "sindh", "peshawar": "khyber pakhtunkhwa", "mardan": "khyber pakhtunkhwa",
                 "quetta": "balochistan", "murree": "punjab", "jhang": "punjab", "sheikhupura": "punjab"}
# Urdu gender of the few nouns before which the HFAD possessive particle is written (ka / ki): writer's own
# knowledge of Urdu, NOT checked by a native speaker.
URDU_GENDER = {"name": "m", "house": "m", "school": "m", "book": "f", "bag": "m", "pen": "m", "pencil": "f", "notebook": "f",
               "mother": "f", "father": "m", "brother": "m", "sister": "f", "friend female": "m", "teacher": "m", "car": "f",
               "shop": "f", "office": "m", "room": "m", "shirt": "f", "shoe": "m", "cat": "f", "dog": "m", "homework": "m",
               "birthday": "f", "wedding": "f", "village": "m", "city": "m", "bicycle": "f", "mobile phone": "m", "son": "m",
               "daughter": "f", "wife": "f", "husband": "m", "job": "f", "class": "f", "color": "m", "age": "f", "price": "f"}


class Lex:
    """The word classes as weighted bags of internal keys. A key is `usable` when the vocabulary has it."""

    def __init__(self, vocab: sv.Vocab) -> None:
        self.vocab = vocab
        self.usable = set(vocab.entries)
        self.wished: set[str] = set()         # marked "?" in the lexicon
        self.unknown: dict[str, list[str]] = {}   # listed without "?" but not in the vocabulary (reported)
        self.bags: dict[str, sc.Bag] = {}
        self.members: dict[str, set[str]] = {}
        specs = dict(lx.CLASSES)
        specs.update(EXTRA_CLASSES)
        specs.update(FRAME_CLASSES)
        pending = {}
        for name, spec in specs.items():
            if isinstance(spec, tuple):
                pending[name] = spec
                continue
            self._add(name, self._parse(name, spec))
        for name, (_u, parts, wts) in pending.items():
            items: dict[str, float] = {}
            for part, w in zip(parts, wts):
                bag = self.bags[part]
                for k, kw in zip(bag.items, bag.weights):
                    items[k] = max(items.get(k, 0.0), kw * w / bag.total * 20)
            self._add(name, items)
        framed = set().union(*self.members.values())
        excl = self._keys(lx.GENERIC_EXCLUDE)
        adj_excl = self._keys(lx.CLASSES["ADJ_EXCLUDE"])
        abstract = ("tion", "ment", "ness", "ity", "ance", "ence", "ism", "ship", "ics", "ology", "sis", "ing", "cy", "ure")
        cand = {k for c in lx.GENERIC_OBJECT_CATS for k in vocab.keys_in_category(c) if k not in framed and k not in excl}
        topicish = {k for k in cand if k.split("@")[0].endswith(abstract) or " to " in k or " of " in k}
        self._add("GEN_OBJECT", {k: 1.0 for k in cand - topicish})
        self._add("GEN_PLACE", {k: 1.0 for c in lx.GENERIC_PLACE_CATS for k in vocab.keys_in_category(c)
                                if k not in framed and k not in excl})
        topics = {k for c in lx.GENERIC_TOPIC_CATS for k in vocab.keys_in_category(c) if k not in framed and k not in excl}
        self._add("GEN_TOPIC", {k: 1.0 for k in (topics | topicish) - self.members["GEN_OBJECT"] - self.members["GEN_PLACE"]})
        self._add("ADJ_GENERIC", {k: 1.0 for k in vocab.keys_in_category("adjectives") if k not in framed and k not in adj_excl})
        self.verbs = parse_frames()
        verb_keys = {f["key"] for f in self.verbs}
        self.framed_verbs = verb_keys

    def _keys(self, spec: str) -> set[str]:
        return {p.strip().lstrip("?").split("*")[0].strip() for p in spec.replace("\n", " ").split(";") if p.strip()}

    def _parse(self, name: str, spec) -> dict[str, float]:
        items: dict[str, float] = {}
        if isinstance(spec, dict):
            minus = self._keys(spec.get("minus", ""))
            for c in spec.get("cats", []):
                for k in self.vocab.keys_in_category(c):
                    if k not in minus:
                        items[k] = 1.0
            spec = spec.get("plus", "")
        for part in spec.replace("\n", " ").split(";"):
            part = part.strip()
            if not part:
                continue
            w = 1.0
            if "*" in part:
                part, ws = part.rsplit("*", 1)
                w = float(ws)
            part = part.strip()
            wished = part.startswith("?")
            key = part.lstrip("?").strip()
            if w <= 0:
                items.pop(key, None)
                continue
            if wished and key not in self.usable:
                self.wished.add(key)
            elif key not in self.usable:
                self.unknown.setdefault(name, []).append(key)
                self.wished.add(key)
            items[key] = w
        return items

    def _add(self, name: str, items: dict[str, float]) -> None:
        keys = sorted(items)
        self.bags[name] = sc.Bag(keys, [items[k] for k in keys])
        self.members[name] = set(keys)

    # ---- English
    def en(self, key: str) -> str:
        if key in lx.EN:
            return lx.EN[key]
        return key.split("@")[0]

    def proper(self, key: str) -> bool:
        return any(key in self.members[c] for c in lx.PROPER_CLASSES)

    def name(self, key: str) -> str:
        e = self.en(key)
        if key not in lx.EN and self.proper(key):
            e = " ".join(w if w in ("e", "of", "ul") else w.capitalize() for w in e.split())
        return e

    def ntype(self, key: str) -> str:
        if self.proper(key):
            return "proper"
        thing = key in self.members["CLASS_THING"] or key in self.members["DEVICE"]
        if key in lx.MASS or key in self.members["DRINK"] or (key in self.members["SUBJECT"] and not thing) \
                or key in self.members["SPICE"] or (key in self.members["SPORT"] and key != "game") \
                or key in self.members["SPORT_ACT"] or key in self.members["LANGUAGE"]:
            return "mass"
        e = self.en(key)
        if key in lx.PLURAL or (e.endswith("s") and not e.endswith(("ss", "us", "is")) and len(e) > 3 and key not in (
                "bus", "glass@kitchen", "class", "dress@clothes-accessories", "lens", "atlas", "tennis", "chess", "physics",
                "compass", "gas", "canvas", "circus", "octopus", "walrus", "hippopotamus", "rhinoceros", "cactus", "iris")):
            return "plural"
        return "count"

    def np(self, key: str, det: str = "a") -> str:
        e = self.name(key)
        t = self.ntype(key)
        if e.startswith(("the ", "a ", "an ")):
            return e
        if t == "proper":
            return e
        if det == "bare":
            return e
        if det == "a":
            return a_an(e) if t == "count" else e
        if det == "pl":
            return plural(e, lx.IRREGULAR_PLURAL) if t == "count" else e
        if det == "some":
            return "some " + (plural(e, lx.IRREGULAR_PLURAL) if t == "count" else e)
        return "the " + e

    def plural_en(self, key: str) -> str:
        e = self.name(key)
        return plural(e, lx.IRREGULAR_PLURAL) if self.ntype(key) == "count" else e


def parse_frames() -> list[dict]:
    out = []
    for line in FRAMES.strip().splitlines():
        b = [x.strip() for x in line.split("|")]
        if len(b) < 6:
            continue
        flags = b[5].split()
        f = {"key": b[0], "en": b[1], "obj": b[2], "det": b[3] or "the", "w": float(b[4]), "like": "L" in flags,
             "imp": "I" in flags, "nowant": "X" in flags, "state": "W" in flags, "place": "", "subj": ""}
        for fl in flags:
            if fl.startswith("P:"):
                f["place"] = fl[2:]
            if fl.startswith("S:"):
                f["subj"] = fl[2:]
        out.append(f)
    return out


# ------------------------------------------------------------------------------------------------ people
class P:
    """A subject: sign keys + English + what agreement needs."""

    def __init__(self, keys, en, per="3", pl=False, gen="m", obj_keys=None, obj_en=None, poss_en=None, kind="noun") -> None:
        self.keys, self.en, self.per, self.pl, self.gen, self.kind = list(keys), en, per, pl, gen, kind
        self.obj_keys = list(obj_keys) if obj_keys is not None else list(keys)
        self.obj_en = obj_en or en
        self.poss_en = poss_en or (en + "'s")

    def third_sg(self) -> bool:
        return self.per == "3" and not self.pl

    def be(self) -> str:
        if self.per == "1" and not self.pl:
            return "am"
        return "is" if self.third_sg() else "are"

    def pres(self, base: str) -> str:
        return v3(base) if self.third_sg() else base

    def do(self) -> str:
        return "does" if self.third_sg() else "do"


FEMALE_KIN = {"mother", "sister", "elder sister", "daughter", "wife", "grandmother paternal", "grandmother maternal",
              "maternal grandmother", "aunt khala", "aunt phuppi", "daughter in law", "brothers daughter", "sisters daughter",
              "brothers wife", "granddaughter maternal", "granddaughter paternal", "fiancee", "girl", "woman", "old woman",
              "nurse", "maid", "queen", "princess"}


class Writer:
    def __init__(self, vocab: sv.Vocab, seed: int | str = 0, function_words: str = "mixed", hfad_share: float = 0.25) -> None:
        self.vocab = vocab
        self.lex = Lex(vocab)
        self.g = sc.Gen(seed)
        self.g.classes = self.lex.bags
        self.function_words = function_words
        self.hfad_share = hfad_share
        self.style = "bare"
        self.tag = ""

    # ---- per sentence
    def begin(self) -> None:
        self.g.begin()
        self.tag = ""
        if self.function_words == "none":
            self.style = "bare"
        elif self.function_words == "all":
            self.style = "hfad"
        else:
            self.style = "hfad" if self.g.chance(self.hfad_share) else "bare"

    def en(self, key: str) -> str:
        return self.lex.en(key)

    # ---- function words (only in "hfad" style)
    def cop(self, s: P) -> list[str]:
        if self.style != "hfad":
            return []
        return [s.be()]

    def cop3(self, plural_: bool = False) -> list[str]:
        if self.style != "hfad":
            return []
        return ["are" if plural_ else "is"]

    def fut(self, s: P) -> list[str]:
        if self.style != "hfad":
            return []
        if s.gen == "f":
            return ["gi"]
        return ["gy"] if (s.pl or s.per == "2") else ["ga"]

    def past(self, s: P) -> list[str]:
        if self.style != "hfad" or not self.g.chance(0.5):
            return []
        if s.gen == "f":
            return ["thi"]
        return ["thy"] if (s.pl or s.per == "2") else ["tha"]

    def ka(self, noun_key: str) -> list[str]:
        if self.style != "hfad" or noun_key not in URDU_GENDER:
            return []
        return ["ki"] if URDU_GENDER[noun_key] == "f" else ["ka"]

    # ---- word order choices
    def neg(self, before: list[str], verb: list[str]) -> list[str]:
        if self.g.chance(0.8):
            return before + ["not"] + verb
        self.tag = ".neg_after"
        return before + verb + ["not"]

    def wh(self, before: list[str], word: str, verb: list[str]) -> list[str]:
        if not verb:
            return before + [word]
        if self.g.chance(0.7):
            return before + [word] + verb
        self.tag = ".wh_last"
        return before + verb + [word]

    # ---- people
    def pron(self, kinds: str = "i you we he she they") -> P:
        k = self.g.choice(kinds.split(), None if self.g.uniform else
                          [{"i": 8, "you": 5, "we": 4, "he": 3, "she": 3, "they": 2}[x] for x in kinds.split()])
        if k == "i":
            return P(["i"], "I", "1", False, self.g.choice(["m", "f"]), ["me"], "me", "my", "pron")
        if k == "you":
            return P(["you"], "you", "2", False, "m", ["you"], "you", "your", "pron")
        if k == "we":
            return P(["we"], "we", "1", True, "m", ["us"], "us", "our", "pron")
        if k == "he":
            return P(["that"], "he", "3", False, "m", ["that"], "him", "his", "pron")
        if k == "she":
            return P(["that"], "she", "3", False, "f", ["that"], "her", "her", "pron")
        return P(["that"], "they", "3", True, "m", ["them"], "them", "their", "pron")

    def poss_keys(self, owner: P, noun_key: str) -> list[str]:
        """Signs of "owner's" in front of a noun."""
        if owner.kind == "pron":
            if owner.keys == ["i"]:
                return ["mine@pronouns"]
            if owner.keys == ["we"]:
                return ["our"]
            return owner.keys + self.ka(noun_key)
        return owner.keys + self.ka(noun_key)

    def kin(self, owner: P | None = None, kinds: str = "i you we") -> P:
        k = self.g.pick("FAMILY")
        o = owner or self.pron(kinds)
        self.kin_ok(o, k)
        en = f"{o.poss_en} {self.en(k)}"
        s = P(self.poss_keys(o, k) + [k], en, "3", False, "f" if k in FEMALE_KIN else "m")
        s.noun = k
        return s

    @staticmethod
    def kin_ok(o: P, k: str) -> None:
        """No "our husband", "her wife", "his husband"."""
        if k in ("husband", "wife") and (o.keys == ["we"] or (k == "wife" and o.gen == "f" and o.per == "3")
                                         or (k == "husband" and o.gen == "m" and o.per == "3")):
            raise Skip

    def person(self) -> P:
        k = self.g.pick("PERSON_N")
        s = P([k], "the " + self.en(k), "3", False, "f" if k in FEMALE_KIN else "m")
        s.noun = k
        return s

    def people(self) -> P:
        k = self.g.pick("PERSON_PL")
        en = {"everybody": "everybody", "people": "people", "parents": "my parents"}.get(k, "the " + self.en(k))
        keys = ["mine@pronouns", k] if k == "parents" else [k]
        s = P(keys, en, "3", k != "everybody", "m")
        s.noun = k
        return s

    def subject(self, pron: float = 0.5, kin: float = 0.28, people: float = 0.05, kinds: str = "i you we he she they") -> P:
        r = self.g.choice(["pron", "kin", "person", "people"], [pron, kin, max(0.0, 1 - pron - kin - people), people])
        if r == "pron":
            return self.pron(kinds)
        if r == "kin":
            return self.kin()
        if r == "people":
            return self.people()
        return self.person()

    def class_subject(self, cls: str) -> P:
        k = self.g.pick(cls)
        s = P([k], "the " + self.en(k), "3", False, "f" if k in FEMALE_KIN else "m")
        if k in ("mother", "grandmother paternal"):
            s = P(["mine@pronouns", k], "my " + self.en(k), "3", False, "f")
        s.noun = k
        return s

    # ---- time
    def time(self, kind: str):
        if kind == "past":
            k = self.g.pick("T_PAST")
            return [k], {"yesterday": "yesterday", "last night": "last night"}.get(k, k)
        if kind == "fut":
            k = self.g.pick("T_FUT")
            return [k], self.en(k)
        c = self.g.choice(["T_NOW", "T_PART", "T_FREQ", "DAY"], [2, 4, 3, 2])
        k = self.g.pick(c)
        if c == "T_PART":
            return [k], {"morning": "in the morning", "evening": "in the evening", "night": "at night",
                         "afternoon": "in the afternoon", "noon": "at noon"}[k]
        if c == "DAY":
            return [k], "on " + self.lex.name(k)
        if c == "T_FREQ":
            return [k], {"daily": "every day"}.get(k, self.en(k))
        return [k], self.en(k)

    def with_time(self, t: list[str], s: list[str]) -> list[str]:
        if not t:
            return s
        return t + s if self.g.chance(0.7) else s + t

    def place_in(self, cls: str):
        k = self.g.pick(cls)
        e = self.en(k)
        if k == "house":
            return [k, "in"], "at home", k
        prep = "at" if k in ("school", "college", "university", "bus stop", "airport", "train station", "office", "market", "beach") \
            else ("on" if k in ("farm", "street", "playground", "roof") else "in")
        return [k, "in"], f"{prep} the {e}", k


COMPANIONS = ["friend female", "friend female", "brother", "sister", "mother", "father", "cousin", "best friend", "teacher"]


def S_(en: str) -> str:
    return cap(" ".join(en.split())) + "."


def Q_(en: str) -> str:
    return cap(" ".join(en.split())) + "?"


def tail(en: str, t_en: str) -> str:
    if not t_en:
        return en
    return f"{en} {t_en}"


TEMPLATES: list[tuple[str, float, object]] = []


def T(name: str, weight: float):
    def deco(fn):
        TEMPLATES.append((name, weight, fn))
        return fn
    return deco


# ================================================================================================ actions
def act_core(w: Writer, f: dict):
    """(subject, signs before the verb, English after the verb, place key or None)."""
    lex = w.lex
    if f["subj"]:
        s = w.class_subject(f["subj"])
    else:
        s = w.subject()
    obj, obj_en = [], ""
    if f["obj"]:
        k = w.g.pick(f["obj"])
        det = f["det"]
        if f["obj"] == "LIKEABLE" and k in lex.members["COLOR"]:
            obj, obj_en = [k, "color"], f"the colour {lex.en(k)}"
        else:
            obj, obj_en = [k], lex.np(k, det)
        if f["key"] in ("want", "need", "buy", "eat") and lex.ntype(k) == "count" and w.g.chance(0.18):
            n = w.g.pick("NUM_SMALL")
            obj, obj_en = [n, k], f"{lex.en(n)} {lex.plural_en(k)}"
    pre, post_en, place = [], "", None
    if f["place"] and w.g.chance(0.35):
        pk, pe, place = w.place_in(f["place"])
        pre, post_en = pk, " " + pe
    elif not f["subj"] and f["like"] and w.g.chance(0.12):
        c = w.g.choice(COMPANIONS)
        if s.kind != "pron":
            raise Skip
        own = s.poss_en
        pre = (["mine@pronouns"] if s.keys == ["i"] else (["our"] if s.keys == ["we"] else s.keys)) + [c, "with"]
        post_en = f" with {own} {lex.en(c)}"
    return s, pre + obj, (" " + obj_en if obj_en else "") + post_en, place


NOPLAN = {"forget", "lose", "break", "fall", "yawn", "shiver", "bleed", "dream", "sneak", "argue", "gossip", "cry", "scream",
          "fight", "cheat", "complain", "worry", "steal"}


@T("act", 150)
def t_act(w: Writer):
    f = w.g.choice(w.lex.verbs, [x["w"] for x in w.lex.verbs])
    s, mid, rest, place = act_core(w, f)
    v, en = f["key"], f["en"]
    cons = ["decl", "habit", "neg", "want", "should", "need", "like", "past", "past_neg", "fut", "fut_neg", "yn", "what",
            "who", "when", "where", "why", "imp", "imp_neg", "because", "can"]
    wt = [10, 0 if f["state"] else 8, 6, 0 if f["nowant"] else 5, 0 if f["state"] else 2.5, 0 if f["nowant"] else 1.5, 4 if f["like"] else 0,
          0 if f["state"] else 7, 0 if f["state"] else 2, 0 if f["state"] else 7, 0 if f["state"] else 2, 6,
          3 if f["obj"] else 0, 3, 0 if f["state"] else 2.5, 3 if f["place"] else 0, 2,
          6 if f["imp"] else 0, 3 if f["imp"] else 0, 1.5 if f["like"] else 0, 0 if f["state"] else 1.5]
    c = w.g.choice(cons, wt)
    name = f"act.{c}"
    if v in NOPLAN and c not in ("decl", "neg", "past", "past_neg", "yn", "who", "why"):
        raise Skip      # nobody plans to forget, lose, break or fall
    if c not in ("decl", "habit", "want", "need", "past", "fut") and any(k in w.lex.members["NUM_SMALL"] for k in mid):
        raise Skip      # "two apples" only in plain statements
    if c == "decl":
        return name, s.keys + mid + [v], S_(f"{s.en} {s.pres(en)}{rest}"), "statement"
    if c == "habit":
        t, t_en = w.time("pres")
        return name, w.with_time(t, s.keys) + mid + [v], S_(tail(f"{s.en} {s.pres(en)}{rest}", t_en)), "statement"
    if c == "neg":
        return name, w.neg(s.keys + mid, [v]), S_(f"{s.en} {s.do()} not {en}{rest}"), "negative"
    if c == "want":
        if w.g.chance(0.2):
            return "act.want_neg", w.neg(s.keys + mid + [v], ["want"]), S_(f"{s.en} {s.do()} not want to {en}{rest}"), "negative"
        return name, s.keys + mid + [v, "want"], S_(f"{s.en} {s.pres('want')} to {en}{rest}"), "statement"
    if c == "should":
        if s.kind == "pron" and s.per == "3":
            raise Skip
        return name, s.keys + mid + [v, "should"], S_(f"{s.en} should {en}{rest}"), "statement"
    if c == "need":
        return name, s.keys + mid + [v, "need"], S_(f"{s.en} {s.pres('need')} to {en}{rest}"), "statement"
    if c == "like":
        if w.g.chance(0.2):
            return "act.like_neg", w.neg(s.keys + mid + [v], ["like"]), S_(f"{s.en} {s.do()} not like to {en}{rest}"), "negative"
        return name, s.keys + mid + [v, "like"], S_(f"{s.en} {s.pres('like')} to {en}{rest}"), "statement"
    if c in ("past", "past_neg"):
        t, t_en = w.time("past")
        if c == "past":
            return name, t + s.keys + mid + [v] + w.past(s), S_(f"{s.en} {vpast(en)}{rest} {t_en}"), "statement"
        return name, w.neg(t + s.keys + mid, [v]), S_(f"{s.en} did not {en}{rest} {t_en}"), "negative"
    if c in ("fut", "fut_neg"):
        t, t_en = w.time("fut")
        if c == "fut":
            return name, t + s.keys + mid + [v] + w.fut(s), S_(f"{s.en} will {en}{rest} {t_en}"), "statement"
        return name, w.neg(t + s.keys + mid, [v] + w.fut(s)), S_(f"{s.en} will not {en}{rest} {t_en}"), "negative"
    if c == "yn":
        if s.keys == ["i"] or s.keys == ["we"]:
            raise Skip
        lead = ["what"] if w.style == "hfad" else []
        return name, lead + s.keys + mid + [v], Q_(f"{s.do()} {s.en} {en}{rest}"), "question"
    if c == "what":
        return name, w.wh(s.keys, "what", [v]), Q_(f"what {s.do()} {s.en} {en}"), "question"
    if c == "who":
        return name, ["who"] + mid + [v], Q_(f"who {v3(en)}{rest}"), "question"
    if c == "when":
        return name, w.wh(s.keys + mid, "when", [v]), Q_(f"when {s.do()} {s.en} {en}{rest}"), "question"
    if c == "where":
        if place is None:
            raise Skip
        obj_only = mid[2:]
        en_obj = rest[: rest.rfind(" at ")] if rest.endswith("at home") or " at the " in rest else rest[: rest.rfind(" in the ")]
        return name, w.wh(s.keys + obj_only, "where", [v]), Q_(f"where {s.do()} {s.en} {en}{en_obj}"), "question"
    if c == "why":
        if w.g.chance(0.4):
            return "act.why_not", w.wh(s.keys + mid, "why", ["not", v]), Q_(f"why {s.do()} {s.en} not {en}{rest}"), "question"
        return name, w.wh(s.keys + mid, "why", [v]), Q_(f"why {s.do()} {s.en} {en}{rest}"), "question"
    if c == "imp":
        lead = ["you"] if w.g.chance(0.25) else []
        pol = ["please"] if w.g.chance(0.12) else []
        return name, pol + lead + mid + [v], S_(("please " if pol else "") + f"{en}{rest}"), "command"
    if c == "imp_neg":
        return name, w.neg(mid, [v]), S_(f"do not {en}{rest}"), "command"
    if c == "can":
        return name, s.keys + mid + [v, "can@ability"], S_(f"{s.en} can {en}{rest}"), "statement"
    r = w.g.pick("FEEL_REASON")
    if s.kind == "pron" and s.per == "3":
        raise Skip
    return name, w.neg(s.keys + mid, [v]) + ["because"] + s.keys[-1:] + [r] + w.cop(s), \
        S_(f"{s.en} {s.do()} not {en}{rest} because {'he' if s.per == '3' and s.gen == 'm' else ('she' if s.per == '3' else s.en)} {s.be()} {w.en(r)}"), "negative"


@T("go", 40)
def t_go(w: Writer):
    lex = w.lex
    s = w.subject()
    c0 = w.g.choice(["PLACE_GO", "CITY", "COUNTRY", "LANDMARK", "NATURE_PLACE"], [12, 2.5, 1, 1, 1])
    p = w.g.pick(c0)
    to = "home" if p == "house" else ("to " + lex.np(p, "the"))
    pre, post = [], ""
    k = w.g.choice(["none", "with", "by"], [8, 2, 2])
    if k == "with":
        c = w.g.choice(COMPANIONS)
        if s.kind != "pron" or p in ("washroom", "bathroom", "bedroom"):
            raise Skip
        pre = (["mine@pronouns"] if s.keys == ["i"] else (["our"] if s.keys == ["we"] else s.keys)) + [c, "with"]
        post = f" with {s.poss_en} {lex.en(c)}"
    elif k == "by":
        if c0 in ("COUNTRY",):
            v_ = w.g.choice(["airplane", "ship"], [4, 1])
        else:
            v_ = w.g.pick("VEHICLE")
            if v_ not in ("car", "bus", "bicycle", "motorcycle", "rickshaw", "train", "taxi", "van", "cycle", "minibus", "wagon", "jeep"):
                raise Skip
        pre, post = [v_, "in"], f" by {lex.en(v_)}"
    core = pre + [p]
    cons = ["decl", "habit", "neg", "want", "should", "need", "past", "past_neg", "fut", "fut_neg", "yn", "when", "where", "why",
            "imp", "imp_neg", "who", "lets"]
    c = w.g.choice(cons, [8, 8, 5, 5, 2, 3, 8, 2, 8, 2, 5, 3, 5, 2, 5, 2, 2, 2])
    name = f"go.{c}"
    if c == "decl":
        return name, s.keys + core + ["go"], S_(f"{s.en} {s.pres('go')} {to}{post}"), "statement"
    if c == "habit":
        t, t_en = w.time("pres")
        return name, w.with_time(t, s.keys) + core + ["go"], S_(tail(f"{s.en} {s.pres('go')} {to}{post}", t_en)), "statement"
    if c == "neg":
        return name, w.neg(s.keys + core, ["go"]), S_(f"{s.en} {s.do()} not go {to}{post}"), "negative"
    if c == "want":
        return name, s.keys + core + ["go", "want"], S_(f"{s.en} {s.pres('want')} to go {to}{post}"), "statement"
    if c == "should":
        if s.kind == "pron" and s.per == "3":
            raise Skip
        return name, s.keys + core + ["go", "should"], S_(f"{s.en} should go {to}{post}"), "statement"
    if c == "need":
        return name, s.keys + core + ["go", "need"], S_(f"{s.en} {s.pres('need')} to go {to}{post}"), "statement"
    if c in ("past", "past_neg"):
        t, t_en = w.time("past")
        verb = ["go"]
        if w.style == "hfad" and c == "past":
            verb = ["gei"] if s.gen == "f" else (["gey"] if (s.pl or s.per == "2") else ["gia"])
        if c == "past":
            return name, t + s.keys + core + verb + w.past(s), S_(f"{s.en} went {to}{post} {t_en}"), "statement"
        return name, w.neg(t + s.keys + core, ["go"]), S_(f"{s.en} did not go {to}{post} {t_en}"), "negative"
    if c in ("fut", "fut_neg"):
        t, t_en = w.time("fut")
        if c == "fut":
            return name, t + s.keys + core + ["go"] + w.fut(s), S_(f"{s.en} will go {to}{post} {t_en}"), "statement"
        return name, w.neg(t + s.keys + core, ["go"] + w.fut(s)), S_(f"{s.en} will not go {to}{post} {t_en}"), "negative"
    if c == "yn":
        if s.keys in (["i"], ["we"]):
            raise Skip
        return name, (["what"] if w.style == "hfad" else []) + s.keys + core + ["go"], Q_(f"{s.do()} {s.en} go {to}{post}"), "question"
    if c == "when":
        return name, w.wh(s.keys + core, "when", ["go"]), Q_(f"when {s.do()} {s.en} go {to}{post}"), "question"
    if c == "where":
        return name, w.wh(s.keys + pre, "where", ["go"]), Q_(f"where {s.do()} {s.en} go{post}"), "question"
    if c == "why":
        return name, w.wh(s.keys + core, "why", ["go"]), Q_(f"why {s.do()} {s.en} go {to}{post}"), "question"
    if c == "imp":
        return name, (["you"] if w.g.chance(0.3) else []) + core + ["go"], S_(f"go {to}{post}"), "command"
    if c == "imp_neg":
        return name, w.neg(core, ["go"]), S_(f"do not go {to}{post}"), "command"
    if c == "who":
        if pre:
            raise Skip
        return name, ["who"] + core + ["go"], Q_(f"who goes {to}{post}"), "question"
    if pre and pre[-1] == "with":
        raise Skip
    return name, ["we"] + core + ["go"], S_(f"let us go {to}{post}"), "command"


@T("come", 12)
def t_come(w: Writer):
    lex = w.lex
    s = w.subject()
    k = w.g.choice(["from", "here", "home", "school"], [5, 3, 3, 3])
    if k == "from":
        p = w.g.pick(w.g.choice(["CITY", "COUNTRY", "PLACE_GO"], [4, 2, 4]))
        core, en = [p, "from"], f"from {lex.np(p, 'the')}" if p != "house" else "from home"
    elif k == "here":
        core, en = ["here"], "here"
    elif k == "home":
        core, en = ["house"], "home"
    else:
        p = w.g.pick("PLACE_GO")
        if p == "house":
            raise Skip
        core, en = [p], "to " + lex.np(p, "the")
    c = w.g.choice(["decl", "neg", "past", "fut", "fut_neg", "yn", "when", "imp", "habit", "why_not"], [5, 4, 7, 7, 2, 4, 4, 4, 4, 1.5])
    name = f"come.{c}"
    if len(s.keys) == 1 and len(core) == 1 and c in ("decl", "imp") and k != "school":
        pass
    if c == "decl":
        return name, s.keys + core + ["come"], S_(f"{s.en} {s.pres('come')} {en}"), "statement"
    if c == "habit":
        t, t_en = w.time("pres")
        return name, w.with_time(t, s.keys) + core + ["come"], S_(tail(f"{s.en} {s.pres('come')} {en}", t_en)), "statement"
    if c == "neg":
        return name, w.neg(s.keys + core, ["come"]), S_(f"{s.en} {s.do()} not come {en}"), "negative"
    if c == "past":
        t, t_en = w.time("past")
        verb = ["come"]
        if w.style == "hfad":
            verb = ["aaei"] if s.gen == "f" else (["aaey"] if (s.pl or s.per == "2") else ["aaia"])
        return name, t + s.keys + core + verb, S_(f"{s.en} came {en} {t_en}"), "statement"
    if c in ("fut", "fut_neg"):
        t, t_en = w.time("fut")
        if c == "fut":
            return name, t + s.keys + core + ["come"] + w.fut(s), S_(f"{s.en} will come {en} {t_en}"), "statement"
        return name, w.neg(t + s.keys + core, ["come"] + w.fut(s)), S_(f"{s.en} will not come {en} {t_en}"), "negative"
    if c == "yn":
        if s.keys in (["i"], ["we"]):
            raise Skip
        return name, (["what"] if w.style == "hfad" else []) + s.keys + core + ["come"], Q_(f"{s.do()} {s.en} come {en}"), "question"
    if c == "when":
        return name, w.wh(s.keys + core, "when", ["come"]), Q_(f"when {s.do()} {s.en} come {en}"), "question"
    if c == "why_not":
        return name, w.wh(s.keys + core, "why", ["not", "come"]), Q_(f"why {s.do()} {s.en} not come {en}"), "question"
    t = w.g.choice([([], ""), (["tomorrow"], " tomorrow"), (["now"], " now"), (["again"], " again")], [4, 3, 2, 1])
    if core == ["here"] and not t[0]:
        raise Skip      # "come here" is a real test sentence
    return name, t[0] + core + ["come"], S_(f"come {en}{t[1]}"), "command"


# ================================================================================================ "X is Y"
@T("is.person_adj", 26)
def t_is_adj(w: Writer):
    s = w.subject()
    a = w.g.pick("ADJ_FEEL" if w.g.chance(0.55) else "ADJ_TRAIT")
    ae = w.en(a)
    c = w.g.choice(["plain", "very", "neg", "yn", "why", "today", "past", "but"], [8, 4, 4, 5, 2, 2, 2, 0])
    name = f"is.person_adj.{c}"
    if c == "plain":
        return name, s.keys + [a] + w.cop(s), S_(f"{s.en} {s.be()} {ae}"), "statement"
    if c == "very":
        return name, s.keys + ["very", a] + w.cop(s), S_(f"{s.en} {s.be()} very {ae}"), "statement"
    if c == "neg":
        return name, s.keys + [a, "not"] + w.cop(s), S_(f"{s.en} {s.be()} not {ae}"), "negative"
    if c == "yn":
        if s.keys in (["i"], ["we"]):
            raise Skip
        return name, (["what"] if w.style == "hfad" else []) + s.keys + [a] + w.cop(s), Q_(f"{s.be()} {s.en} {ae}"), "question"
    if c == "why":
        if s.keys in (["i"], ["we"]) or a not in w.lex.members["ADJ_FEEL"]:
            raise Skip
        return name, s.keys + [a, "why"] + w.cop(s), Q_(f"why {s.be()} {s.en} {ae}"), "question"
    if c == "today":
        if a not in w.lex.members["ADJ_FEEL"]:
            raise Skip
        return name, ["today"] + s.keys + [a] + w.cop(s), S_(f"{s.en} {s.be()} {ae} today"), "statement"
    if c == "past":
        if a not in w.lex.members["ADJ_FEEL"]:
            raise Skip
        was = "was" if s.be() in ("am", "is") else "were"
        return name, ["yesterday"] + s.keys + [a] + w.past(s), S_(f"{s.en} {was} {ae} yesterday"), "statement"
    b = w.g.pick("ADJ_TRAIT")
    if b == a or a not in w.lex.members["ADJ_TRAIT"]:
        raise Skip
    return name, s.keys + [a] + w.cop(s) + ["but", b, "not"], S_(f"{s.en} {s.be()} {ae} but not {w.en(b)}"), "statement"


@T("is.person_prof", 10)
def t_is_prof(w: Writer):
    s = w.subject(pron=0.5, kin=0.5, people=0)
    p = w.g.pick("PROF_COMMON")
    if getattr(s, "noun", None) in ("teacher", "doctor", "tutor", "coach", "boss", "baby") or getattr(s, "noun", None) == p:
        raise Skip
    art = a_an(w.en(p))
    c = w.g.choice(["plain", "neg", "yn", "become", "become_q", "what_work"], [8, 2, 3, 5, 1, 2])
    name = f"is.person_prof.{c}"
    if c == "plain":
        return name, s.keys + [p] + w.cop(s), S_(f"{s.en} {s.be()} {art}"), "statement"
    if c == "neg":
        return name, s.keys + [p, "not"] + w.cop(s), S_(f"{s.en} {s.be()} not {art}"), "negative"
    if c == "yn":
        if s.keys in (["i"], ["we"]):
            raise Skip
        return name, (["what"] if w.style == "hfad" else []) + s.keys + [p] + w.cop(s), Q_(f"{s.be()} {s.en} {art}"), "question"
    if c == "become":
        if p in ("student", "worker", "maid", "servant", "laborer", "sweeper"):
            raise Skip
        return name, s.keys + [p, "become", "want"], S_(f"{s.en} {s.pres('want')} to become {art}"), "statement"
    if c == "become_q":
        return name, w.wh(["you"], "what", ["become", "want"]), Q_("what do you want to become"), "question"
    s2 = w.subject(pron=0.5, kin=0.5, people=0, kinds="you he she")
    return name, w.wh(s2.keys, "what", ["work", "do"]), Q_(f"what work {s2.do()} {s2.en} do"), "question"


@T("prof.works_at", 5)
def t_prof_place(w: Writer):
    p = w.g.pick("PROF_COMMON")
    if p not in PROF_PLACE:
        raise Skip
    pl = PROF_PLACE[p]
    pe = "at home" if pl == "house" else (f"in the {w.en(pl)}" if pl != "farm" else "on the farm")
    c = w.g.choice(["plain", "where", "who"], [6, 3, 2])
    if c == "plain":
        return "prof.works_at", [p, pl, "in", "work"], S_(f"{a_an(w.en(p))} works {pe}"), "statement"
    if c == "where":
        return "prof.works_where", w.wh([p], "where", ["work"]), Q_(f"where does {a_an(w.en(p))} work"), "question"
    return "prof.who_works", ["who", pl, "in", "work"], Q_(f"who works {pe}"), "question"


def a_thing(w: Writer):
    c = w.g.choice(["CLASS_THING", "HOUSE_THING", "KITCHEN_TOOL", "DEVICE", "CLOTHES", "VEHICLE", "FRUIT", "VEG", "DISH", "DRINK"],
                   [8, 5, 2, 3, 3, 2, 3, 1.5, 3, 1.5])
    return w.g.pick(c), c


def thing_adj(w: Writer, k: str, c: str) -> str:
    if c in ("FRUIT", "VEG", "DISH", "DRINK"):
        return w.g.pick("ADJ_FOOD")
    a = w.g.pick("ADJ_THING")
    return a


@T("is.this", 22)
def t_this(w: Writer):
    lex = w.lex
    if w.g.chance(0.25):
        k, c = w.g.pick(w.g.choice(["PET", "FARM_ANIMAL", "ZOO_ANIMAL", "BIRD", "SEA_ANIMAL", "INSECT"], [3, 2, 3, 2, 1, 1])), "ANIMAL"
    else:
        k, c = a_thing(w)
    d = w.g.choice([("this", "this", "these"), ("that", "that", "those")], [3, 1])
    t = lex.ntype(k)
    this = d[2] if t == "plural" else d[1]
    be = "are" if t == "plural" else "is"
    v = w.g.choice(["plain", "poss", "adj", "color", "neg", "yn", "what", "whose", "price", "where"], [6, 6, 4, 3, 2.5, 3, 0.6, 2, 2, 4])
    name = f"is.this.{v}"
    if v == "plain":
        return name, [d[0], k] + w.cop3(t == "plural"), S_(f"{this} {be} {lex.np(k, 'a')}"), "statement"
    if v == "poss":
        o = w.pron("i you we he she")
        return name, [d[0]] + w.poss_keys(o, k) + [k] + w.cop3(t == "plural"), S_(f"{this} {be} {o.poss_en} {lex.name(k)}"), "statement"
    if v == "adj":
        a = thing_adj(w, k, c) if c != "ANIMAL" else w.g.pick("ADJ_ANIMAL")
        e = f"{w.en(a)} {lex.name(k)}"
        return name, [d[0], a, k] + w.cop3(t == "plural"), S_(f"{this} {be} {a_an(e) if t == 'count' else e}"), "statement"
    if v == "color":
        if c in ("FRUIT", "VEG", "DISH", "DRINK", "ANIMAL", "DEVICE"):
            raise Skip
        col = w.g.pick("COLOR")
        e = f"{w.en(col)} {lex.name(k)}"
        return name, [d[0], col, k] + w.cop3(t == "plural"), S_(f"{this} {be} {a_an(e) if t == 'count' else e}"), "statement"
    if v == "neg":
        return name, [d[0], k, "not"] + w.cop3(t == "plural"), S_(f"{this} {be} not {lex.np(k, 'a')}"), "negative"
    if v == "yn":
        return name, (["what"] if w.style == "hfad" else []) + [d[0], k] + w.cop3(t == "plural"), Q_(f"{be} {this} {lex.np(k, 'a')}"), "question"
    if v == "what":
        return name, [d[0], "what"] + w.cop3(), Q_(f"what is {d[1]}"), "question"
    if v == "whose":
        return name, [d[0], k, "whose"] + w.cop3(t == "plural"), Q_(f"whose {lex.name(k)} {be} {this}"), "question"
    if v == "price":
        if c in ("VEHICLE", "ANIMAL", "DEVICE", "DRINK"):
            raise Skip
        if w.g.chance(0.5):
            return name, [d[0], k, "price", "what"] + w.cop3(), Q_(f"what is the price of {this} {lex.name(k)}"), "question"
        n = w.g.pick("NUM_PRICE")
        return "is.this.price_is", [d[0], k, "price", n, "pakistani rupee"] + w.cop3(), S_(f"{this} {lex.name(k)} costs {lex.en(n)} rupees"), "statement"
    o = w.pron("i you we he she")
    return name, w.poss_keys(o, k) + [k, "where"] + w.cop3(t == "plural"), Q_(f"where {be} {o.poss_en} {lex.name(k)}"), "question"


@T("is.thing_adj", 16)
def t_thing_adj(w: Writer):
    lex = w.lex
    k, c = a_thing(w)
    a = thing_adj(w, k, c)
    t = lex.ntype(k)
    be = "are" if t == "plural" else "is"
    o = w.g.choice(["det", "poss", "bare"], [4, 4, 2])
    if o == "poss":
        ow = w.pron("i you we he she")
        head, hen = w.poss_keys(ow, k) + [k], f"{ow.poss_en} {lex.name(k)}"
    elif o == "det":
        d = w.g.choice([("this", "this", "these"), ("that", "that", "those")])
        head, hen = [d[0], k], f"{d[2] if t == 'plural' else d[1]} {lex.name(k)}"
    else:
        head, hen = [k], lex.np(k, "the")
    v = w.g.choice(["plain", "very", "neg", "yn", "and"], [8, 4, 3, 3, 1.5])
    name = f"is.thing_adj.{v}"
    cp = w.cop3(t == "plural")
    if v == "plain":
        return name, head + [a] + cp, S_(f"{hen} {be} {w.en(a)}"), "statement"
    if v == "very":
        return name, head + ["very", a] + cp, S_(f"{hen} {be} very {w.en(a)}"), "statement"
    if v == "neg":
        return name, head + [a, "not"] + cp, S_(f"{hen} {be} not {w.en(a)}"), "negative"
    if v == "yn":
        return name, (["what"] if w.style == "hfad" else []) + head + [a] + cp, Q_(f"{be} {hen} {w.en(a)}"), "question"
    b = thing_adj(w, k, c)
    if b == a:
        raise Skip
    return name, head + [a, "and", b] + cp, S_(f"{hen} {be} {w.en(a)} and {w.en(b)}"), "statement"


@T("is.where", 16)
def t_where(w: Writer):
    lex = w.lex
    v = w.g.choice(["thing_in", "person_in", "where_person", "where_place", "place_near", "there_is"], [6, 6, 3, 4, 4, 4])
    if v == "thing_in":
        k = w.g.pick(w.g.choice(["CLASS_THING", "HOUSE_THING", "LOSABLE"], [5, 3, 3]))
        cont = w.g.choice([("bag", "in", "in the bag"), ("desk", "at", "on the desk"), ("chair", "at", "on the chair"),
                           ("cupboard", "in", "in the cupboard"), ("classroom", "in", "in the classroom"), ("house", "in", "at home"),
                           ("kitchen", "in", "in the kitchen"), ("bedroom", "in", "in the bedroom"), ("car", "in", "in the car"),
                           ("here", "", "here"), ("there", "", "there"), ("table", "at", "on the table"), ("shelf", "at", "on the shelf"),
                           ("bed", "at", "on the bed"), ("room", "in", "in the room"), ("box", "in", "in the box")],
                          [5, 4, 2, 3, 3, 3, 2, 2, 1, 3, 3, 4, 2, 2, 3, 2])
        if cont[0] == k:
            raise Skip
        ow = w.pron("i you we he she")
        t = lex.ntype(k)
        be = "are" if t == "plural" else "is"
        loc = [cont[0]] + ([cont[1]] if cont[1] else [])
        head, hen = (w.poss_keys(ow, k) + [k], f"{ow.poss_en} {lex.name(k)}") if w.g.chance(0.6) else ([k], lex.np(k, "the"))
        c = w.g.choice(["plain", "neg", "yn"], [6, 2, 2])
        if c == "plain":
            return "is.where.thing_in", head + loc + w.cop3(t == "plural"), S_(f"{hen} {be} {cont[2]}"), "statement"
        if c == "neg":
            return "is.where.thing_not_in", head + loc + ["not"] + w.cop3(t == "plural"), S_(f"{hen} {be} not {cont[2]}"), "negative"
        return "is.where.thing_in_q", (["what"] if w.style == "hfad" else []) + head + loc + w.cop3(t == "plural"), Q_(f"{be} {hen} {cont[2]}"), "question"
    if v == "person_in":
        s = w.subject(pron=0.3, kin=0.5)
        p = w.g.pick(w.g.choice(["PLACE_GO", "ROOM", "CITY"], [6, 3, 2]))
        pe = "at home" if p == "house" else ("in " + lex.np(p, "the"))
        c = w.g.choice(["plain", "neg", "yn", "today"], [6, 2, 2, 2])
        if c == "plain":
            return "is.where.person_in", s.keys + [p, "in"] + w.cop(s), S_(f"{s.en} {s.be()} {pe}"), "statement"
        if c == "neg":
            return "is.where.person_not_in", s.keys + [p, "in", "not"] + w.cop(s), S_(f"{s.en} {s.be()} not {pe}"), "negative"
        if c == "today":
            return "is.where.person_in_today", ["today"] + s.keys + [p, "in"] + w.cop(s), S_(f"{s.en} {s.be()} {pe} today"), "statement"
        if s.keys in (["i"], ["we"]):
            raise Skip
        return "is.where.person_in_q", (["what"] if w.style == "hfad" else []) + s.keys + [p, "in"] + w.cop(s), Q_(f"{s.be()} {s.en} {pe}"), "question"
    if v == "where_person":
        s = w.subject(pron=0.3, kin=0.6, kinds="you he she they")
        return "is.where.where_person", s.keys + ["where"] + w.cop(s), Q_(f"where {s.be()} {s.en}"), "question"
    if v == "where_place":
        p = w.g.pick(w.g.choice(["PLACE_GO", "ROOM", "LANDMARK", "CITY"], [6, 2, 1.5, 1.5]))
        return "is.where.where_place", [p, "where"] + w.cop3(), Q_(f"where is {lex.np(p, 'the')}"), "question"
    if v == "place_near":
        p = w.g.pick("PLACE_GO")
        a = w.g.pick("ADJ_PLACE")
        ae = w.en(a)
        if a in ("closed", "open") and p in ("house", "village", "city", "garden", "farm", "beach"):
            raise Skip
        c = w.g.choice(["plain", "very", "neg", "yn", "from"], [6, 3, 2, 3, 3])
        pe = "home" if p == "house" else lex.np(p, "the")
        if c == "plain":
            return "is.place_adj", [p, a] + w.cop3(), S_(f"{pe} is {ae}"), "statement"
        if c == "very":
            return "is.place_adj.very", [p, "very", a] + w.cop3(), S_(f"{pe} is very {ae}"), "statement"
        if c == "neg":
            return "is.place_adj.neg", [p, a, "not"] + w.cop3(), S_(f"{pe} is not {ae}"), "negative"
        if c == "yn":
            return "is.place_adj.q", (["what"] if w.style == "hfad" else []) + [p, a] + w.cop3(), Q_(f"is {pe} {ae}"), "question"
        if a not in ("near", "far"):
            raise Skip
        p2 = w.g.pick("PLACE_GO")
        if p2 == p:
            raise Skip
        p2e = "home" if p2 == "house" else lex.np(p2, "the")
        return "is.place_far_from", [p, p2, "from", a] + w.cop3(), S_(f"{pe} is {'near' if a == 'near' else 'far from'} {p2e}"), "statement"
    r = w.g.pick("ROOM")
    k = w.g.pick("HOUSE_THING")
    if k in ("money", "passport", "ticket", "identity card", "luggage", "gift", "wallet", "purse", "handbag", "handkerchief"):
        raise Skip
    t = lex.ntype(k)
    n = []
    ne = lex.np(k, "a")
    if t == "count" and w.g.chance(0.4):
        nk = w.g.pick("NUM_SMALL")
        n, ne = [nk], f"{lex.en(nk)} {lex.plural_en(k)}"
    be = "are" if (t == "plural" or n) else "is"
    return "is.there_is", [r, "in"] + n + [k] + w.cop3(be == "are"), S_(f"there {be} {ne} in the {lex.en(r)}"), "statement"


@T("ask.wh", 12)
def t_wh(w: Writer):
    lex = w.lex
    v = w.g.choice(["who_that", "who_role", "how_kin", "how_thing", "event_when", "which", "how_many", "why_event"],
                   [2, 4, 4, 3, 5, 3, 4, 0])
    if v == "who_that":
        d = w.g.choice([("that", "that"), ("this", "this")])
        if w.g.chance(0.5):
            k = w.g.pick("PERSON_N")
            return "ask.who_is_that", [d[0], k, "who"] + w.cop3(), Q_(f"who is {d[1]} {lex.en(k)}"), "question"
        return "ask.who_is", [d[0], "who"] + w.cop3(), Q_(f"who is {d[1]}"), "question"
    if v == "who_role":
        o = w.pron("you he she we")
        k = w.g.choice(["teacher", "friend female", "doctor", "principal", "boss", "best friend", "neighbour", "coach", "tutor"])
        return "ask.who_is_your", w.poss_keys(o, k) + [k, "who"] + w.cop3(), Q_(f"who is {o.poss_en} {lex.en(k)}"), "question"
    if v == "how_kin":
        s = w.kin(kinds="you")
        return "ask.how_is", s.keys + ["how"] + w.cop3(), Q_(f"how is {s.en}"), "question"
    if v == "how_thing":
        o = w.pron("you he she")
        k = w.g.choice(["school", "job", "house", "class", "health", "homework", "examination@classroom", "journey", "holidays", "work"])
        ke = {"examination@classroom": "exam", "house": "house"}.get(k, lex.en(k))
        be = "are" if k == "holidays" else "is"
        return "ask.how_is_your", w.poss_keys(o, k) + [k, "how"] + w.cop3(k == "holidays"), Q_(f"how {be} {o.poss_en} {ke}"), "question"
    if v == "event_when":
        e = w.g.pick("EVENT")
        ee = {"examination@classroom": "exam"}.get(e, lex.en(e))
        if w.g.chance(0.4):
            o = w.pron("you he she we")
            if e not in ("birthday", "wedding", "examination@classroom", "holiday", "holidays", "interview", "class", "test", "appointment", "operation"):
                raise Skip
            return "ask.when_is_your", w.poss_keys(o, e) + [e, "when"] + w.cop3(), Q_(f"when is {o.poss_en} {ee}"), "question"
        return "ask.when_is", [e, "when"] + w.cop3(), Q_(f"when is the {ee}"), "question"
    if v == "which":
        c = w.g.choice(["SUBJECT", "SPORT", "COLOR", "FRUIT"], [3, 3, 2, 2])
        word = {"SUBJECT": ("subject", "subject"), "SPORT": ("game", "game"), "COLOR": ("color", "colour"), "FRUIT": ("fruit", "fruit")}[c]
        o = w.pron("you he she")
        return "ask.which_like", o.keys + ["which", word[0], "like"], Q_(f"which {word[1]} {o.do()} {o.en} like"), "question"
    k = w.g.choice([("brother", "brothers"), ("sister", "sisters"), ("child", "children"), ("friend female", "friends"), ("book", "books"),
                    ("pencil", "pencils"), ("student", "students"), ("teacher", "teachers"), ("cousin", "cousins")])
    o = w.pron("you he she")
    if k[0] in ("student", "teacher"):
        pl = w.g.choice([("class", "the class"), ("school", "the school")])
        return "ask.how_many_in", [pl[0], "in", "how many", k[0]] + w.cop3(True), Q_(f"how many {k[1]} are there in {pl[1]}"), "question"
    return "ask.how_many", w.poss_keys(o, k[0]) + ["how many", k[0]] + w.cop3(True), \
        Q_(f"how many {k[1]} {o.do()} {o.en} have"), "question"


@T("num.facts", 12)
def t_num(w: Writer):
    lex = w.lex
    v = w.g.choice(["kin_count", "age", "class_in", "time", "date", "today_day", "have", "grade"], [5, 4, 4, 4, 2, 4, 5, 3])
    if v == "kin_count":
        o = w.pron("i you we he she")
        k = w.g.choice([("brother", "brothers"), ("sister", "sisters"), ("son", "sons"), ("daughter", "daughters"), ("friend female", "friends"),
                        ("cousin", "cousins"), ("child", "children")], [5, 5, 2, 2, 4, 2, 2])
        n = w.g.pick("NUM_SMALL")
        has = "has" if o.third_sg() else "have"
        return "num.kin_count", w.poss_keys(o, k[0]) + [n, k[0]] + w.cop3(True), S_(f"{o.en} {has} {lex.en(n)} {k[1]}"), "statement"
    if v == "age":
        s = w.pron("i you he she") if w.g.chance(0.5) else w.kin()
        n = w.g.pick(w.g.choice(["NUM_SMALL", "NUM_BIG"], [3, 2]))
        young = getattr(s, "noun", "brother") in ("brother", "sister", "son", "daughter", "friend female", "cousin", "best friend")
        if n in ("100", "500") or (not young and n in w.lex.members["NUM_SMALL"]) or (young and n in ("60", "70", "80", "90")):
            raise Skip
        if w.g.chance(0.2):
            return "num.age_q", w.poss_keys(s, "age") + ["age", "what"] + w.cop3(), Q_(f"how old {s.be()} {s.en}"), "question"
        return "num.age", w.poss_keys(s, "age") + ["age", n, "year"] + w.cop3(), S_(f"{s.en} {s.be()} {lex.en(n)} years old"), "statement"
    if v == "class_in":
        n = w.g.pick("NUM_BIG")
        if n in ("500",):
            raise Skip
        k = w.g.choice([("student", "students"), ("boy", "boys"), ("girl", "girls"), ("chair", "chairs"), ("desk", "desks"), ("book", "books")])
        pl = w.g.choice([("class", "the class"), ("classroom", "the classroom"), ("school", "the school"), ("library", "the library")])
        return "num.there_are", [pl[0], "in", n, k[0]] + w.cop3(True), S_(f"there are {lex.en(n)} {k[1]} in {pl[1]}"), "statement"
    if v == "time":
        n = w.g.pick("NUM_HOUR")
        c = w.g.choice(["now", "school", "what", "wake"], [3, 4, 2, 3])
        if c == "now":
            return "num.time_now", ["now", n, "oclock"] + w.cop3(), S_(f"it is {lex.en(n)} o'clock now"), "statement"
        if c == "what":
            return "num.time_q", ["time", "what"] + w.cop3(), Q_("what time is it"), "question"
        if c == "school":
            e = w.g.choice([("school", "school"), ("class", "the class"), ("match game", "the match"), ("examination@classroom", "the exam"),
                            ("meeting", "the meeting"), ("party", "the party"), ("movie", "the film")])
            return "num.starts_at", [e[0], n, "oclock", "start"], S_(f"{e[1]} starts at {lex.en(n)} o'clock"), "statement"
        s = w.subject(kinds="i we he she")
        a = w.g.choice([("wake up", "wake up"), ("sleep", "go to sleep"), ("breakfast", "have breakfast"), ("school", "go to school"),
                        ("house", "come home"), ("dinner", "have dinner"), ("lunch", "have lunch")])
        verb = {"breakfast": ["breakfast", "eat"], "dinner": ["dinner", "eat"], "lunch": ["lunch", "eat"], "school": ["school", "go"],
                "house": ["house", "come"]}.get(a[0], [a[0]])
        return "num.at_oclock", s.keys + [n, "oclock"] + verb, S_(f"{s.en} {s.pres(a[1])} at {lex.en(n)} o'clock"), "statement"
    if v == "date":
        n = w.g.pick("NUM_SMALL")
        m = w.g.pick("MONTH")
        return "num.date", ["today", n, m] + w.cop3(), S_(f"today is {lex.en(n)} {lex.name(m)}"), "statement"
    if v == "today_day":
        t = w.g.choice([("today", "today"), ("tomorrow", "tomorrow"), ("yesterday", "yesterday")], [5, 3, 2])
        d = w.g.pick("DAY")
        be = "was" if t[0] == "yesterday" else "is"
        if w.g.chance(0.2):
            return "num.what_day", [t[0], "which", "day"] + w.cop3(), Q_(f"what day {be} it {t[1]}"), "question"
        return "num.today_is", [t[0], d] + w.cop3(), S_(f"{t[1]} {be} {lex.name(d)}"), "statement"
    if v == "have":
        s = w.subject()
        k, c = a_thing(w)
        if c in ("DISH", "DRINK", "VEG"):
            raise Skip
        has = "has" if s.third_sg() else "have"
        cc = w.g.choice(["plain", "neg", "yn", "num"], [5, 2, 3, 2])
        if cc == "plain":
            return "have.plain", s.keys + [k, "have"], S_(f"{s.en} {has} {lex.np(k, 'a')}"), "statement"
        if cc == "neg":
            return "have.neg", w.neg(s.keys + [k], ["have"]), S_(f"{s.en} {s.do()} not have {lex.np(k, 'a')}"), "negative"
        if cc == "yn":
            if s.keys in (["i"], ["we"]):
                raise Skip
            return "have.q", s.keys + [k, "have"], Q_(f"{s.do()} {s.en} have {lex.np(k, 'a')}"), "question"
        if lex.ntype(k) != "count":
            raise Skip
        n = w.g.pick("NUM_SMALL")
        return "have.num", s.keys + [n, k, "have"], S_(f"{s.en} {has} {lex.en(n)} {lex.plural_en(k)}"), "statement"
    s = w.pron("i he she") if w.g.chance(0.5) else w.kin()
    o = w.g.pick("ORDINAL")
    return "num.grade", s.keys + [o, "class", "in"] + w.cop(s), S_(f"{s.en} {s.be()} in the {lex.en(o)} class"), "statement"


@T("weather", 8)
def t_weather(w: Writer):
    lex = w.lex
    v = w.g.choice(["adj", "noun", "how", "season", "tomorrow", "like"], [5, 5, 2, 3, 2, 2])
    t = w.g.choice([("today", "today"), ("now", "now"), ("", "")], [6, 1, 2])
    tk = [t[0]] if t[0] else []
    if v == "adj":
        a = w.g.pick("WEATHER_ADJ")
        if w.g.chance(0.25):
            return "weather.very", tk + ["weather", "very", a] + w.cop3(), S_(f"the weather is very {w.en(a)} {t[1]}"), "statement"
        if w.g.chance(0.2):
            return "weather.not", tk + ["weather", a, "not"] + w.cop3(), S_(f"the weather is not {w.en(a)} {t[1]}"), "negative"
        return "weather.is", tk + ["weather", a] + w.cop3(), S_(f"the weather is {w.en(a)} {t[1]}"), "statement"
    if v == "noun":
        n = w.g.pick("WEATHER_N")
        ne = {"snowing": "snow", "partly cloudy": "some cloud"}.get(n, lex.en(n))
        if w.g.chance(0.25):
            return "weather.no", tk + [n, "not"] + w.cop3(), S_(f"there is no {ne} {t[1]}"), "negative"
        p = w.g.pick("CITY") if w.g.chance(0.3) else None
        if p:
            return "weather.in_city", tk + [p, "in", n] + w.cop3(), S_(f"there is {ne} in {lex.name(p)} {t[1]}"), "statement"
        return "weather.there_is", tk + [n] + w.cop3(), S_(f"there is {ne} {t[1]}"), "statement"
    if v == "how":
        return "weather.how", tk + ["weather", "how"] + w.cop3(), Q_(f"how is the weather {t[1]}"), "question"
    if v == "season":
        s = w.g.pick("SEASON")
        a = {"summer": "hot", "winter": "cold weather", "spring": "pleasant", "autumn": "pleasant", "monsoon": "rain"}[s]
        if s == "monsoon":
            return "weather.season", [s, "in", "very", "rain"] + w.cop3(), S_("there is a lot of rain in the monsoon"), "statement"
        return "weather.season", [s, "in", "weather", a] + w.cop3(), S_(f"the weather is {w.en(a)} in {lex.en(s)}"), "statement"
    if v == "tomorrow":
        n = w.g.choice([("rain", "rain"), ("storm", "be a storm"), ("snowing", "snow")], [5, 1, 1])
        return "weather.tomorrow", ["tomorrow", n[0], "sure"], S_(f"it will surely {n[1]} tomorrow"), "statement"
    s = w.subject()
    n = w.g.choice([("rain", "rain"), ("winter", "winter"), ("summer", "summer"), ("spring", "spring"), ("snowing", "snow")])
    return "weather.like", s.keys + [n[0], "like"], S_(f"{s.en} {s.pres('like')} {n[1]}"), "statement"


@T("health", 10)
def t_health(w: Writer):
    lex = w.lex
    v = w.g.choice(["disease", "body", "need_med", "doctor", "proc", "feel"], [6, 5, 4, 4, 2, 3])
    s = w.subject(pron=0.5, kin=0.4)
    has = "has" if s.third_sg() else "have"
    if v == "disease":
        d = w.g.pick("DISEASE")
        de = lex.np(d, "a") if lex.en(d) not in ("pain",) else "pain"
        if lex.en(d).endswith("ness") or d in lx.MASS:
            de = lex.en(d)
        c = w.g.choice(["plain", "neg", "yn", "past"], [6, 2, 3, 2])
        if c == "plain":
            return "health.has", s.obj_keys + [d] + w.cop3(), S_(f"{s.en} {has} {de}"), "statement"
        if c == "neg":
            return "health.has_not", s.obj_keys + [d, "not"] + w.cop3(), S_(f"{s.en} {s.do()} not have {de}"), "negative"
        if c == "yn":
            if s.keys in (["i"], ["we"]):
                raise Skip
            return "health.has_q", (["what"] if w.style == "hfad" else []) + s.obj_keys + [d] + w.cop3(), Q_(f"{s.do()} {s.en} have {de}"), "question"
        return "health.had", ["yesterday"] + s.obj_keys + [d] + (["tha"] if w.style == "hfad" else []), S_(f"{s.en} had {de} yesterday"), "statement"
    if v == "body":
        b = w.g.pick("BODY_PART")
        be = lex.en(b)
        o = w.pron("i you he she") if s.kind != "pron" else s
        c = w.g.choice(["pain", "hurt", "where"], [5, 4, 2])
        if c == "pain":
            return "health.body_pain", w.poss_keys(o, b) + [b, "in", "ache"] + w.cop3(), S_(f"{o.en} {'has' if o.third_sg() else 'have'} a pain in {o.poss_en} {be}"), "statement"
        if c == "hurt":
            return "health.body_hurts", w.poss_keys(o, b) + [b, "hurt"], S_(f"{o.poss_en} {be} hurts"), "statement"
        return "health.where_pain", ["you", "ache", "where"] + w.cop3(), Q_("where does it hurt"), "question"
    if v == "need_med":
        m = w.g.pick("MED_THING")
        c = w.g.choice(["need", "take", "give", "buy"], [5, 4, 3, 3])
        if c == "need":
            return "health.need", s.keys + [m, "need"], S_(f"{s.en} {s.pres('need')} {lex.np(m, 'a')}"), "statement"
        if c == "take":
            if m not in ("medicine", "panadol", "aspirin", "brufen", "syrup medicine", "antibiotic", "antibiotics", "vitamin", "joshanda", "strepsils"):
                raise Skip
            return "health.take_med", ["you", m, "eat"] if w.g.chance(0.5) else [m, "eat"], S_(f"take {lex.np(m, 'the')}"), "command"
        if c == "give":
            return "health.doctor_gives", ["doctor"] + s.obj_keys + [m, "give"], S_(f"the doctor gives {s.obj_en} {lex.np(m, 'a')}"), "statement"
        return "health.buy_med", s.keys + ["pharmacy", "from", m, "buy"], S_(f"{s.en} {s.pres('buy')} {lex.np(m, 'a')} from the pharmacy"), "statement"
    if v == "doctor":
        c = w.g.choice(["go", "need", "call", "check", "nurse"], [5, 3, 2, 3, 2])
        if c == "go":
            if s.keys == ["i"]:
                raise Skip      # "I need / have to go to ..." is close to real test sentences: other subjects only
            return "health.go_doctor", s.keys + ["doctor", "go", "should"], S_(f"{s.en} should go to the doctor"), "statement"
        if c == "need":
            return "health.need_doctor", s.keys + ["doctor", "need"], S_(f"{s.en} {s.pres('need')} a doctor"), "statement"
        if c == "call":
            return "health.call_doctor", ["doctor", "call"], S_("call the doctor"), "command"
        if c == "check":
            return "health.doctor_checks", ["doctor"] + (s.obj_keys if s.kind == "pron" else s.keys) + ["check"], S_(f"the doctor checks {s.obj_en}"), "statement"
        return "health.nurse_helps", ["nurse", "patient", "help"], S_("the nurse helps the patient"), "statement"
    if v == "proc":
        p = w.g.pick("MED_PROC")
        pe = lex.np(p, "a")
        c = w.g.choice(["need", "tomorrow", "when"], [4, 3, 2])
        if c == "need":
            return "health.need_proc", s.keys + [p, "need"], S_(f"{s.en} {s.pres('need')} {pe}"), "statement"
        if c == "tomorrow":
            return "health.proc_tomorrow", ["tomorrow"] + w.poss_keys(s, p) + [p] + w.cop3(), S_(f"{s.poss_en} {lex.en(p)} is tomorrow"), "statement"
        return "health.proc_when", w.poss_keys(s, p) + [p, "when"] + w.cop3(), Q_(f"when is {s.poss_en} {lex.en(p)}"), "question"
    a = w.g.choice([("better", "better"), ("sick", "sick"), ("dizzy", "dizzy"), ("weak", "weak"), ("healthy", "well"), ("tired", "tired")])
    return "health.feel", s.keys + [a[0], "feel"], S_(f"{s.en} {s.pres('feel')} {a[1]}"), "statement"


@T("give", 16)
def t_give(w: Writer):
    lex = w.lex
    k = w.g.pick(w.g.choice(["CLASS_THING", "FRUIT", "DISH", "DRINK", "HOUSE_THING", "MED_THING", "LOSABLE"], [6, 2, 3, 2, 2, 1, 2]))
    verb = w.g.choice([("give", "give", "gave"), ("show", "show", "showed"), ("bring", "bring", "brought"), ("send", "send", "sent"),
                       ("lend", "lend", "lent")], [8, 3, 3, 1.5, 1])
    if verb[0] in ("show", "lend", "send") and k in lex.members["DISH"] | lex.members["DRINK"] | lex.members["FRUIT"]:
        raise Skip
    oe = lex.np(k, "a")
    c = w.g.choice(["imp", "imp_neg", "decl", "past", "fut", "yn", "who", "please"], [6, 1.5, 5, 4, 4, 2, 1.5, 3])
    if c in ("imp", "imp_neg", "please"):
        r = w.subject(pron=0.5, kin=0.4, kinds="i we he she they")
        if r.keys == ["i"] and (k == "apple" or False):
            raise Skip
        rk = r.obj_keys if r.kind == "pron" else r.keys + (["to"] if w.style == "hfad" else [])
        if c == "imp":
            return "give.imp", rk + [k, verb[0]], S_(f"{verb[1]} {r.obj_en} {lex.np(k, 'the')}"), "command"
        if c == "please":
            return "give.please", ["please"] + rk + [k, verb[0]], S_(f"please {verb[1]} {r.obj_en} {lex.np(k, 'the')}"), "command"
        return "give.imp_neg", w.neg(rk + [k], [verb[0]]), S_(f"do not {verb[1]} {r.obj_en} {lex.np(k, 'the')}"), "command"
    s = w.subject()
    r = w.subject(pron=0.5, kin=0.4)
    if r.en == s.en or (r.kind == "pron" and s.kind == "pron" and r.per == s.per and r.per != "3"):
        raise Skip
    rk = r.obj_keys if r.kind == "pron" else r.keys + (["to"] if w.style == "hfad" else [])
    if c == "decl":
        return "give.decl", s.keys + rk + [k, verb[0]], S_(f"{s.en} {s.pres(verb[1])} {r.obj_en} {oe}"), "statement"
    if c == "past":
        return "give.past", ["yesterday"] + s.keys + rk + [k, verb[0]], S_(f"{s.en} {verb[2]} {r.obj_en} {oe} yesterday"), "statement"
    if c == "fut":
        return "give.fut", ["tomorrow"] + s.keys + rk + [k, verb[0]] + w.fut(s), S_(f"{s.en} will {verb[1]} {r.obj_en} {oe} tomorrow"), "statement"
    if c == "yn":
        if s.keys in (["i"], ["we"]):
            raise Skip
        return "give.q", s.keys + rk + [k, verb[0]], Q_(f"{s.do()} {s.en} {verb[1]} {r.obj_en} {oe}"), "question"
    return "give.who", ["who"] + rk + [k, verb[0]], Q_(f"who {v3(verb[1])} {r.obj_en} {oe}"), "question"


PERSON_VERB_WEIGHTS = [8, 6, 4, 5, 4, 4, 2, 1.5, 0, 1.5, 1, 2, 0, 3, 1.5, 1, 1, 1, 1, 0, 3, 1.5, 1, 2, 2, 2, 3, 3, 0.5, 0.7, 0.7, 0.7, 1,
                       0.7, 0.5, 1]


@T("misc.small", 12)
def t_misc(w: Writer):
    """Hobbies, music, meals, spices, kings and continents: small word groups with their own short frames."""
    lex = w.lex
    v = w.g.choice(["hobby", "instrument", "meal", "spice", "royal", "continent"], [5, 3, 5, 3, 1.5, 1])
    if v == "hobby":
        s = w.subject()
        k = w.g.pick("SPORT_ACT")
        ke = lex.en(k)
        c = w.g.choice(["like", "learn", "daily", "neg", "yn", "good"], [5, 3, 3, 2, 3, 2])
        if c == "like":
            return "hobby.like", s.keys + [k, "like"], S_(f"{s.en} {s.pres('like')} {ke}"), "statement"
        if c == "learn":
            return "hobby.learn", s.keys + [k, "learn", "want"], S_(f"{s.en} {s.pres('want')} to learn {ke}"), "statement"
        if c == "daily":
            return "hobby.daily", ["daily"] + s.keys + [k, "do"], S_(f"{s.en} {s.pres('do')} {ke} every day"), "statement"
        if c == "neg":
            return "hobby.not_like", w.neg(s.keys + [k], ["like"]), S_(f"{s.en} {s.do()} not like {ke}"), "negative"
        if c == "yn":
            return "hobby.like_q", ["you", k, "like"], Q_(f"do you like {ke}"), "question"
        return "hobby.good", [k, "health", "for", "good"] + w.cop3(), S_(f"{ke} is good for health"), "statement"
    if v == "instrument":
        s = w.subject()
        k = w.g.pick("INSTRUMENT")
        ke = lex.en(k)
        c = w.g.choice(["learn", "like", "buy", "this", "yn"], [4, 3, 2, 3, 2])
        if c == "learn":
            return "music.learn", s.keys + [k, "learn"], S_(f"{s.en} {s.pres('learn')} the {ke}"), "statement"
        if c == "like":
            return "music.like", s.keys + [k, "like"], S_(f"{s.en} {s.pres('like')} the {ke}"), "statement"
        if c == "buy":
            return "music.buy", s.keys + [k, "buy", "want"], S_(f"{s.en} {s.pres('want')} to buy {a_an(ke)}"), "statement"
        if c == "this":
            return "music.this", ["this", k] + w.cop3(), S_(f"this is {a_an(ke)}"), "statement"
        return "music.learn_q", ["you", k, "learn", "want"], Q_(f"do you want to learn the {ke}"), "question"
    if v == "meal":
        m = w.g.pick("MEAL")
        me = lex.en(m)
        c = w.g.choice(["eat", "ready", "what", "in", "time", "not_yet"], [5, 4, 3, 5, 3, 2])
        if c == "eat":
            s = w.subject()
            t, t_en = {"breakfast": (["morning"], "in the morning"), "lunch": (["afternoon"], "in the afternoon"),
                       "dinner": (["night"], "at night")}[m] if w.g.chance(0.5) else ([], "")
            return "meal.eat", w.with_time(t, s.keys) + [m, "eat"], S_(tail(f"{s.en} {s.pres('eat')} {me}", t_en)), "statement"
        if c == "ready":
            return "meal.ready", [m, "ready"] + w.cop3(), S_(f"{me} is ready"), "statement"
        if c == "what":
            return "meal.what", ["today", m, "in", "what"] + w.cop3(), Q_(f"what is for {me} today"), "question"
        if c == "in":
            s = w.subject()
            d = w.g.pick("DISH")
            return "meal.in", s.keys + [m, "in", d, "eat"], S_(f"{s.en} {s.pres('eat')} {lex.np(d, 'bare')} for {me}"), "statement"
        if c == "time":
            n = w.g.pick("NUM_HOUR")
            return "meal.time", s_keys_none() + [m, n, "oclock"] + w.cop3(), S_(f"{me} is at {lex.en(n)} o'clock"), "statement"
        s = w.subject()
        return "meal.not_yet", w.neg(s.keys + [m], ["eat"]), S_(f"{s.en} did not eat {me}"), "negative"
    if v == "spice":
        k = w.g.pick("SPICE")
        ke = lex.en(k)
        c = w.g.choice(["buy", "kitchen", "need", "less", "no"], [4, 3, 4, 2, 3])
        if c == "buy":
            s = w.subject()
            return "spice.buy", s.keys + ["market", "from", k, "buy"], S_(f"{s.en} {s.pres('buy')} {ke} from the market"), "statement"
        if c == "kitchen":
            return "spice.kitchen", ["kitchen", "in", k] + w.cop3(), S_(f"there is {ke} in the kitchen"), "statement"
        if c == "need":
            return "spice.need", ["mother", k, "need"], S_(f"Mother needs {ke}"), "statement"
        d = w.g.choice([("tea", "the tea"), ("soup", "the soup"), ("curry", "the curry"), ("rice", "the rice"), ("salad", "the salad")])
        if c == "less":
            return "spice.less", [d[0], "in", k, "less"] + w.cop3(), S_(f"there is too little {ke} in {d[1]}"), "statement"
        return "spice.none", [d[0], "in", k, "not"] + w.cop3(), S_(f"there is no {ke} in {d[1]}"), "negative"
    if v == "royal":
        k = w.g.pick("ROYAL")
        ke = lex.en(k)
        c = w.g.choice(["story", "castle", "was"], [4, 3, 3])
        if c == "story":
            return "royal.story", ["this", "story", k, "about"] + w.cop3(), S_(f"this story is about {a_an(ke)}"), "statement"
        if c == "castle":
            return "royal.castle", [k, "castle", "in", "live"], S_(f"the {ke} lives in a castle"), "statement"
        ad = w.g.choice(["kind", "rich", "brave", "wise"])
        return "royal.was", [k, "very", ad], S_(f"the {ke} was very {ad}"), "statement"
    k = w.g.pick("CONTINENT")
    return "place.continent", [k, w.g.choice(["big"]), "continent"] + w.cop3(), S_(f"{lex.name(k)} is a big continent"), "statement"


def s_keys_none() -> list[str]:
    return []


@T("person_obj", 14)
def t_person_obj(w: Writer):
    """Verbs whose object is a person."""
    verb = w.g.choice([("help", "help", "helped", 8), ("love", "love", "loved", 6), ("call", "call", "called", 4), ("meet", "meet", "met", 5),
                       ("visit", "visit", "visited", 4), ("ask", "ask", "asked", 4), ("tell", "tell", "told", 2), ("follow", "follow", "followed", 1.5),
                       ("thank", "thank", "thanked", 0), ("hug", "hug", "hugged", 1.5), ("tease", "tease", "teased", 1), ("obey", "obey", "obeyed", 2),
                       ("respect", "respect", "respected", 0), ("wait", "wait for", "waited for", 3), ("forgive", "forgive", "forgave", 1.5),
                       ("scold", "scold", "scolded", 1), ("punish", "punish", "punished", 1), ("encourage", "encourage", "encouraged", 1),
                       ("admire", "admire", "admired", 1), ("trust", "trust", "trusted", 0), ("see", "see", "saw", 3), ("remember", "remember", "remembered", 1.5),
                       ("protect", "protect", "protected", 1), ("invite", "invite", "invited", 2), ("miss", "miss", "missed", 2),
                       ("thank you", "thank", "thanked", 2), ("listen", "listen to", "listened to", 3), ("teach", "teach", "taught", 3),
                       ("hate", "hate", "hated", 0.5), ("ignore", "ignore", "ignored", 0.7), ("annoy", "annoy", "annoyed", 0.7),
                       ("kiss", "kiss", "kissed", 0.7), ("feed", "feed", "fed", 1), ("rescue", "rescue", "rescued", 0.7),
                       ("blame", "blame", "blamed", 0.5), ("praise", "praise", "praised", 1)], PERSON_VERB_WEIGHTS)
    s = w.subject()
    o = w.subject(pron=0.3, kin=0.5, people=0.05)
    if o.en == s.en or (o.kind == "pron" and s.kind == "pron" and o.per == s.per and o.per != "3"):
        raise Skip
    if verb[0] in ("scold", "punish", "teach") and (s.kind == "pron" or getattr(s, "noun", "") not in ("teacher", "mother", "father", "principal")):
        s = w.class_subject("TEACHER") if verb[0] == "teach" else w.g.choice([P(["teacher"], "the teacher"), P(["mine@pronouns", "father"], "my father"),
                                                                                P(["mine@pronouns", "mother"], "my mother", gen="f"), P(["principal"], "the principal")])
        if o.en == s.en:
            raise Skip
    if verb[0] == "obey" and getattr(o, "noun", "") not in ("teacher", "mother", "father", "parents", "principal", "doctor", "coach", "boss",
                                                           "grandfather paternal", "grandmother paternal", "elder brother", "elder sister"):
        raise Skip
    ok = o.obj_keys
    c = w.g.choice(["decl", "neg", "want", "past", "fut", "yn", "who", "imp", "imp_neg", "should", "why"], [8, 3, 3, 6, 5, 3, 3, 4, 1.5, 3, 1.5])
    v, en, past = verb[0], verb[1], verb[2]
    name = f"person_obj.{c}"
    if c == "decl":
        return name, s.keys + ok + [v], S_(f"{s.en} {s.pres(en)} {o.obj_en}"), "statement"
    if c == "neg":
        return name, w.neg(s.keys + ok, [v]), S_(f"{s.en} {s.do()} not {en} {o.obj_en}"), "negative"
    if c == "want":
        return name, s.keys + ok + [v, "want"], S_(f"{s.en} {s.pres('want')} to {en} {o.obj_en}"), "statement"
    if c in ("past", "fut") and v in ("love", "miss", "hate", "admire", "remember", "obey", "tease"):
        raise Skip
    if c == "past":
        return name, ["yesterday"] + s.keys + ok + [v] + w.past(s), S_(f"{s.en} {past} {o.obj_en} yesterday"), "statement"
    if c == "fut":
        return name, ["tomorrow"] + s.keys + ok + [v] + w.fut(s), S_(f"{s.en} will {en} {o.obj_en} tomorrow"), "statement"
    if c == "yn":
        if s.keys in (["i"], ["we"]):
            raise Skip
        return name, (["what"] if w.style == "hfad" else []) + s.keys + ok + [v], Q_(f"{s.do()} {s.en} {en} {o.obj_en}"), "question"
    if c == "who":
        return name, ["who"] + ok + [v], Q_(f"who {v3(en)} {o.obj_en}"), "question"
    if c == "imp":
        if v in ("hate", "annoy", "tease", "ignore", "blame", "scold", "punish", "miss", "love", "see"):
            raise Skip
        return name, ok + [v], S_(f"{en} {o.obj_en}"), "command"
    if c == "imp_neg":
        if v not in ("tease", "annoy", "ignore", "blame", "hate", "follow", "call", "scold", "punish"):
            raise Skip
        return name, w.neg(ok, [v]), S_(f"do not {en} {o.obj_en}"), "command"
    if c == "should":
        if v in ("hate", "annoy", "tease", "ignore", "blame", "miss", "see", "scold", "punish") or (s.kind == "pron" and s.per == "3"):
            raise Skip
        return name, s.keys + ok + [v, "should"], S_(f"{s.en} should {en} {o.obj_en}"), "statement"
    return name, w.wh(s.keys + ok, "why", [v]), Q_(f"why {s.do()} {s.en} {en} {o.obj_en}"), "question"


@T("class.talk", 14)
def t_class(w: Writer):
    lex = w.lex
    v = w.g.choice(["page", "open", "silence", "again", "understand", "question", "homework", "exam", "easy", "late", "bring"],
                   [3, 5, 3, 4, 4, 4, 5, 4, 5, 2, 3])
    if v == "page":
        n = w.g.pick(w.g.choice(["NUM_SMALL", "NUM_BIG"]))
        a = w.g.choice([("read", "read"), ("see", "look at"), ("open", "open to"), ("write", "write")], [4, 2, 3, 1])
        return "class.page", ["page", n, a[0]], S_(f"{a[1]} page {lex.en(n)}"), "command"
    if v == "open":
        k = w.g.pick("OPENABLE")
        a = w.g.choice([("open", "open"), ("close", "close"), ("shut", "shut")], [5, 4, 1])
        o = w.g.choice([([], "the"), (["you"], "your")], [3, 2]) if a[0] != "shut" else ([], "the")
        if a[0] == "open" and k in ("lock", "tap"):
            raise Skip
        return f"class.{a[0]}", (["you", k] if o[0] else [k]) + [a[0]], S_(f"{a[1]} {o[1]} {lex.name(k)}"), "command"
    if v == "silence":
        k = w.g.choice([(["noise", "not", "do"], "do not make noise"), (["quiet", "sit"], "sit quietly"), (["talk", "not"], "do not talk"),
                        (["line", "in", "stand"], "stand in a line"), (["attention", "give"], "pay attention"), (["here", "see"], "look here"),
                        (["blackboard", "see"], "look at the blackboard"), (["whiteboard", "see"], "look at the whiteboard"),
                        (["hand", "up"], "raise your hand"), (["slow", "speak"], "speak slowly"), (["loud", "speak"], "speak loudly"),
                        (["careful", "write"], "write carefully"), (["fast@adjectives", "write"], "write fast"), (["again", "try"], "try again"),
                        (["book", "see"], "look at the book"), (["you", "name", "write"], "write your name"), (["together", "read"], "read together"),
                        (["neat", "write"], "write neatly"), (["listen"], ""), (["all", "stand"], "everybody stand up"), (["all", "sit"], "everybody sit down"),
                        (["cheat", "not"], "do not cheat"), (["fight", "not"], "do not fight"), (["worry", "not"], "do not worry"),
                        (["late", "come", "not"], "do not come late"), (["tomorrow", "early", "come"], "come early tomorrow"),
                        (["hurry", "do"], "hurry up"), (["line", "make"], "make a line"), (["teacher", "listen"], "listen to the teacher")])
        if not k[1]:
            raise Skip
        return "class.order", list(k[0]), S_(k[1]), "command"
    if v == "again":
        a = w.g.choice([("write", "write"), ("say", "say"), ("read", "read"), ("try", "try"), ("explain", "explain"), ("repeat", "repeat"),
                        ("see", "look"), ("do", "do it")])
        if w.g.chance(0.4):
            return "class.again_please", ["please", "again", a[0]], S_(f"please {a[1]} again"), "command"
        return "class.again", ["again", a[0]], S_(f"{a[1]} again"), "command"
    if v == "understand":
        s = w.subject(pron=0.7, kin=0.2)
        k = w.g.pick("SUBJECT") if w.g.chance(0.5) else w.g.choice(["question", "answer noun", "word", "sentence@grammar", "homework", "lesson"])
        ke = lex.np(k, "the") if k not in lex.members["SUBJECT"] else lex.np(k, "bare")
        c = w.g.choice(["neg", "yn", "pos"], [5, 4, 3])
        if c == "neg":
            return "class.not_understand", w.neg(s.keys + [k], ["understand"]), S_(f"{s.en} {s.do()} not understand {ke}"), "negative"
        if c == "yn":
            return "class.understand_q", ["you", k, "understand"], Q_(f"do you understand {ke}"), "question"
        return "class.understand", s.keys + [k, "understand"], S_(f"{s.en} {s.pres('understand')} {ke}"), "statement"
    if v == "question":
        s = w.subject()
        c = w.g.choice(["ask", "have", "answer", "who_knows", "tell"], [5, 3, 4, 3, 3])
        if c == "ask":
            return "class.ask_question", s.keys + ["teacher", "question", "ask"], S_(f"{s.en} {s.pres('ask')} the teacher a question"), "statement"
        if c == "have":
            if s.keys == ["i"]:
                raise Skip      # "I have a question" is a real test sentence
            return "class.has_question", s.keys + ["question", "have"], S_(f"{s.en} {'has' if s.third_sg() else 'have'} a question"), "statement"
        if c == "answer":
            return "class.answer_q", ["you", "question", "answer"] if w.g.chance(0.5) else ["question", "answer"], S_("answer the question"), "command"
        if c == "who_knows":
            return "class.who_knows", ["who", "answer noun", "know"], Q_("who knows the answer"), "question"
        return "class.tell_answer", ["me", "answer noun", "tell"], S_("tell me the answer"), "command"
    if v == "homework":
        s = w.subject()
        c = w.g.choice(["do", "done", "not_done", "forgot", "yn", "check", "submit", "imp"], [5, 3, 3, 3, 3, 2, 2, 3])
        if c == "do":
            t, t_en = w.time("pres")
            return "class.do_homework", w.with_time(t, s.keys) + ["homework", "do"], S_(tail(f"{s.en} {s.pres('do')} {s.poss_en if s.kind == 'pron' else 'the'} homework", t_en)), "statement"
        if c == "done":
            return "class.homework_done", w.poss_keys(s, "homework") + ["homework", "complete"] + w.cop3(), S_(f"{s.poss_en} homework is complete"), "statement"
        if c == "not_done":
            return "class.homework_not_done", w.poss_keys(s, "homework") + ["homework", "complete", "not"] + w.cop3(), S_(f"{s.poss_en} homework is not complete"), "negative"
        if c == "forgot":
            return "class.forgot_homework", s.keys + ["homework", "forget"], S_(f"{s.en} forgot the homework"), "statement"
        if c == "yn":
            return "class.homework_q", ["you", "homework", "do"], Q_("did you do the homework"), "question"
        if c == "check":
            return "class.teacher_checks", ["teacher", "homework", "check"], S_("the teacher checks the homework"), "statement"
        if c == "submit":
            return "class.submit_homework", ["tomorrow", "homework", "submit"], S_("submit the homework tomorrow"), "command"
        return "class.do_homework_imp", ["homework", "do"] if w.g.chance(0.5) else ["you", "homework", "do"], S_("do your homework"), "command"
    if v == "exam":
        s = w.subject()
        e = w.g.choice([("examination@classroom", "exam"), ("test", "test")], [3, 2])
        c = w.g.choice(["tomorrow", "pass", "fail", "prepare", "subject", "result", "difficult"], [4, 4, 2, 3, 4, 3, 3])
        if c == "tomorrow":
            t = w.g.choice([("tomorrow", "tomorrow"), ("today", "today"), ("day after tomorrow", "the day after tomorrow")])
            return "class.exam_day", [t[0], e[0]] + w.cop3(), S_(f"the {e[1]} is {t[1]}"), "statement"
        if c == "pass":
            return "class.passed", s.keys + [e[0], "in", "pass"], S_(f"{s.en} passed the {e[1]}"), "statement"
        if c == "fail":
            if s.kind != "pron" or s.per != "3":
                raise Skip
            return "class.failed", s.keys + [e[0], "in", "fail"], S_(f"{s.en} failed the {e[1]}"), "statement"
        if c == "prepare":
            return "class.prepare_exam", s.keys + [e[0], "prepare"], S_(f"{s.en} {s.pres('prepare')} for the {e[1]}"), "statement"
        if c == "subject":
            sub = w.g.pick("SUBJECT")
            d = w.g.pick("DAY") if w.g.chance(0.5) else None
            if d:
                return "class.subject_exam_day", [d, sub, e[0]] + w.cop3(), S_(f"the {lex.name(sub)} {e[1]} is on {lex.name(d)}"), "statement"
            return "class.subject_exam", ["tomorrow", sub, e[0]] + w.cop3(), S_(f"the {lex.name(sub)} {e[1]} is tomorrow"), "statement"
        if c == "result":
            a = w.g.choice([("good", "good"), ("very good", "very good"), ("bad", "bad")])
            mid = ["very", "good"] if a[0] == "very good" else [a[0]]
            return "class.result", w.poss_keys(s, "result") + ["result"] + mid + w.cop3(), S_(f"{s.poss_en} result is {a[1]}"), "statement"
        a = w.g.choice([("difficult", "difficult"), ("easy", "easy")])
        return "class.exam_was", [e[0], "very", a[0]] + (["tha"] if w.style == "hfad" else []), S_(f"the {e[1]} was very {a[1]}"), "statement"
    if v == "easy":
        sub = w.g.pick("SUBJECT")
        a = w.g.pick("ADJ_SUBJ")
        se = lex.np(sub, "bare")
        c = w.g.choice(["plain", "very", "neg", "yn", "for_me", "fav"], [6, 3, 2, 3, 0, 3])
        if c == "plain":
            return "class.subject_is", [sub, a] + w.cop3(), S_(f"{se} is {w.en(a)}"), "statement"
        if c == "very":
            return "class.subject_very", [sub, "very", a] + w.cop3(), S_(f"{se} is very {w.en(a)}"), "statement"
        if c == "neg":
            return "class.subject_not", [sub, a, "not"] + w.cop3(), S_(f"{se} is not {w.en(a)}"), "negative"
        if c == "yn":
            return "class.subject_q", (["what"] if w.style == "hfad" else []) + [sub, a] + w.cop3(), Q_(f"is {se} {w.en(a)}"), "question"
        o = w.pron("i you he she")
        return "class.favourite", w.poss_keys(o, "subject") + ["favourite", "subject", sub] + w.cop3(), S_(f"{o.poss_en} favourite subject is {se}"), "statement"
    if v == "late":
        s = w.subject()
        c = w.g.choice(["late", "absent", "present", "why_late"], [4, 4, 2, 2])
        if c == "late":
            return "class.is_late", ["today"] + s.keys + ["late"] + w.cop(s), S_(f"{s.en} {s.be()} late today"), "statement"
        if c == "absent":
            return "class.is_absent", ["today"] + s.keys + ["absent"] + w.cop(s), S_(f"{s.en} {s.be()} absent today"), "statement"
        if c == "present":
            return "class.all_present", ["today", "all", "student", "present hazir"] + w.cop3(True), S_("all the students are present today"), "statement"
        return "class.why_late", ["you", "late", "why"] + (["are"] if w.style == "hfad" else []), Q_("why are you late"), "question"
    k = w.g.pick("CLASS_THING")
    c = w.g.choice(["tomorrow", "forgot", "where", "share"], [4, 4, 3, 2])
    if c == "tomorrow":
        return "class.bring_tomorrow", ["tomorrow", k, "bring"], S_(f"bring {lex.np(k, 'a')} tomorrow"), "command"
    s = w.subject()
    if c == "forgot":
        return "class.forgot_thing", s.keys + [k, "house", "in", "forget"], S_(f"{s.en} forgot {lex.np(k, 'the')} at home"), "statement"
    if c == "where":
        return "class.put_where", ["you", k, "where", "put"], Q_(f"where did you put {lex.np(k, 'the')}"), "question"
    return "class.share", ["you", k, "share"], S_(f"share your {lex.name(k)}"), "command"


@T("like2", 10)
def t_like2(w: Writer):
    lex = w.lex
    s = w.subject()
    c = w.g.choice(["FRUIT", "DISH", "DRINK", "SPORT", "SUBJECT", "PET", "ZOO_ANIMAL", "COLOR"], [3, 4, 2, 3, 3, 2, 2, 1])
    a, b = w.g.pick(c), w.g.pick(c)
    if a == b or "game" in (a, b):
        raise Skip
    det = "pl" if c in ("FRUIT", "PET", "ZOO_ANIMAL") else "bare"
    ae, be_ = lex.np(a, det), lex.np(b, det)
    v = w.g.choice(["and", "but", "more", "what", "best"], [5, 5, 3, 3, 0])
    if v == "and":
        return "like.and", s.keys + [a, "and", b, "like"], S_(f"{s.en} {s.pres('like')} {ae} and {be_}"), "statement"
    if v == "but":
        return "like.but", s.keys + [a, "like", "but", b, "not", "like"], S_(f"{s.en} {s.pres('like')} {ae} but not {be_}"), "statement"
    if v == "more":
        return "like.more", s.keys + [b, "than", a, "more", "like"], S_(f"{s.en} {s.pres('like')} {ae} more than {be_}"), "statement"
    o = w.pron("you he she they")
    return "like.what", w.wh(o.keys, "what", ["like"]), Q_(f"what {o.do()} {o.en} like"), "question"


@T("animal", 9)
def t_animal(w: Writer):
    lex = w.lex
    v = w.g.choice(["eat", "live", "adj", "sound", "zoo", "pet", "color", "can"], [5, 5, 6, 2, 4, 4, 3, 2])
    if v in ("eat", "live"):
        f = w.g.choice(ANIMAL_FACTS)
        an = plural(lex.en(f[0]), lx.IRREGULAR_PLURAL)
        if v == "eat":
            verb = "drink" if f[1][0] == "milk" else "eat"
            if w.g.chance(0.25):
                return "animal.what_eat", w.wh([f[0]], "what", [verb]), Q_(f"what do {an} {verb}"), "question"
            return "animal.eats", [f[0], f[1][0], verb], S_(f"{an} {verb} {f[1][1]}"), "statement"
        if w.g.chance(0.25):
            return "animal.where_live", w.wh([f[0]], "where", ["live"]), Q_(f"where do {an} live"), "question"
        return "animal.lives", [f[0], f[2][0], "in", "live"], S_(f"{an} live {f[2][1]}"), "statement"
    if v == "adj":
        k = w.g.pick(w.g.choice(["PET", "FARM_ANIMAL", "ZOO_ANIMAL", "BIRD", "SEA_ANIMAL", "INSECT"], [3, 2, 4, 2, 1, 1]))
        a = w.g.pick("ADJ_ANIMAL")
        if a in ("poisonous",) and k not in ("snake", "cobra", "scorpion", "spider"):
            raise Skip
        if a in ("fast@adjectives",) and k in ("tortoise", "turtle", "snail", "elephant", "cow", "buffalo"):
            raise Skip
        if a in ("big", "huge", "dangerous", "strong", "ferocious", "fierce", "wild") and k in lex.members["INSECT"] | {"rabbit", "sparrow", "kitten", "puppy", "parrot", "pigeon", "hen", "duck", "bunny"}:
            raise Skip
        if a in ("tiny", "small", "cute", "gentle") and k in ("elephant", "lion", "tiger", "whale", "shark", "crocodile", "bear", "hippopotamus", "rhinoceros", "wolf"):
            raise Skip
        d = w.g.choice([("this", "this"), ("that", "that"), ("", "the")])
        head = ([d[0]] if d[0] else []) + [k]
        if w.g.chance(0.3):
            return "animal.very_adj", head + ["very", a] + w.cop3(), S_(f"{d[1]} {lex.en(k)} is very {w.en(a)}"), "statement"
        return "animal.adj", head + [a] + w.cop3(), S_(f"{d[1]} {lex.en(k)} is {w.en(a)}"), "statement"
    if v == "sound":
        k = w.g.choice([("lion", "roar", "the lion roars"), ("bird", "sing", "the bird sings"), ("bird", "fly@verbs", "birds fly"),
                        ("fish", "swim", "fish swim"), ("frog", "jump", "the frog jumps"), ("horse", "run", "the horse runs"),
                        ("snake", "crawl", "the snake crawls"), ("monkey", "jump", "the monkey jumps"), ("dog", "run", "the dog runs"),
                        ("duck", "swim", "ducks swim"), ("eagle", "fly@verbs", "the eagle flies"), ("butterfly", "fly@verbs", "the butterfly flies"),
                        ("rabbit", "jump", "the rabbit jumps"), ("cat", "sleep", "the cat sleeps"), ("dog", "bark@sound", "the dog barks"),
                        ("baby", "cry", "the baby cries"), ("monkey", "climb", "the monkey climbs"), ("parrot", "talk", "the parrot talks"),
                        ("kangaroo", "jump", "the kangaroo jumps"), ("tiger", "roar", "the tiger roars"), ("cheetah", "run", "the cheetah runs")])
        return "animal.does", [k[0], k[1]], S_(k[2]), "statement"
    if v == "zoo":
        s = w.subject()
        k = w.g.pick("ZOO_ANIMAL")
        c = w.g.choice(["saw", "want", "there"], [5, 3, 3])
        if c == "saw":
            return "animal.saw_zoo", ["yesterday"] + s.keys + ["zoo", "in", k, "see"], S_(f"{s.en} saw {lex.np(k, 'a')} at the zoo yesterday"), "statement"
        if c == "want":
            return "animal.want_see", s.keys + ["zoo", "in", k, "see", "want"], S_(f"{s.en} {s.pres('want')} to see {lex.np(k, 'a')} at the zoo"), "statement"
        return "animal.zoo_has", ["zoo", "in", k] + w.cop3(), S_(f"there is {lex.np(k, 'a')} in the zoo"), "statement"
    if v == "pet":
        o = w.pron("i you we he she")
        k = w.g.pick("PET")
        c = w.g.choice(["this", "name", "love", "color"], [5, 0, 4, 3])
        if c == "this":
            return "animal.my_pet", ["this"] + w.poss_keys(o, k) + [k] + w.cop3(), S_(f"this is {o.poss_en} {lex.en(k)}"), "statement"
        if c == "love":
            return "animal.love_pet", o.keys + w.poss_keys(o, k) + [k, "love"], S_(f"{o.en} {o.pres('love')} {o.poss_en} {lex.en(k)}"), "statement"
        col = w.g.choice(["white", "black", "brown", "grey"])
        return "animal.pet_color", w.poss_keys(o, k) + [k, col] + w.cop3(), S_(f"{o.poss_en} {lex.en(k)} is {lex.en(col)}"), "statement"
    if v == "color":
        t = w.g.choice(THING_COLOR)
        if w.g.chance(0.3):
            return "color.what", [t[0], "color", "what"] + w.cop3(), Q_(f"what colour is {'the ' if t[0] in ('sky', 'sun', 'sea', 'blackboard') else ''}{lex.en(t[0])}"), "question"
        return "color.fact", [t[0], t[1]] + w.cop3(), S_(f"{'the ' if t[0] in ('sky', 'sun', 'sea', 'blackboard') else ''}{lex.en(t[0])} is {lex.en(t[1])}"), "statement"
    k = w.g.choice([("bird", "fly@verbs", "birds can fly"), ("fish", "swim", "fish can swim"), ("monkey", "climb", "monkeys can climb"),
                    ("horse", "run", "horses can run"), ("frog", "jump", "frogs can jump"), ("parrot", "speak", "parrots can speak")])
    return "animal.can", [k[0], k[1], "can@ability"], S_(k[2]), "statement"


@T("place.facts", 7)
def t_place(w: Writer):
    lex = w.lex
    v = w.g.choice(["city_prov", "from", "live", "big_city", "country", "visit", "capital", "where_from"], [3, 5, 6, 3, 2, 4, 1, 3])
    if v == "city_prov":
        c = w.g.pick("CITY")
        if c not in CITY_PROVINCE:
            raise Skip
        return "place.city_in", [c, CITY_PROVINCE[c], "in"] + w.cop3(), S_(f"{lex.name(c)} is in {lex.name(CITY_PROVINCE[c])}"), "statement"
    if v == "from":
        s = w.subject()
        c = w.g.pick(w.g.choice(["CITY", "COUNTRY", "PROVINCE"], [5, 2, 2]))
        if w.g.chance(0.2):
            return "place.not_from", s.keys + [c, "from", "not"] + w.cop(s), S_(f"{s.en} {s.be()} not from {lex.name(c)}"), "negative"
        return "place.from", s.keys + [c, "from"] + w.cop(s), S_(f"{s.en} {s.be()} from {lex.name(c)}"), "statement"
    if v == "live":
        s = w.subject()
        c = w.g.pick(w.g.choice(["CITY", "COUNTRY"], [5, 1])) if w.g.chance(0.7) else w.g.choice(["village", "city", "hostel"])
        ce = lex.name(c) if c not in ("village", "city", "hostel") else f"a {c}"
        if w.g.chance(0.2):
            return "place.not_live", w.neg(s.keys + [c, "in"], ["live"]), S_(f"{s.en} {s.do()} not live in {ce}"), "negative"
        return "place.live", s.keys + [c, "in", "live"], S_(f"{s.en} {s.pres('live')} in {ce}"), "statement"
    if v == "big_city":
        c = w.g.pick("CITY")
        a = w.g.choice([("big", "big"), ("beautiful", "beautiful"), ("famous", "famous"), ("old", "old")])
        return "place.big_city", [c, a[0], "city"] + w.cop3(), S_(f"{lex.name(c)} is {a_an(a[1])} city"), "statement"
    if v == "country":
        c = w.g.pick("COUNTRY")
        if c == "pakistan":
            k = w.g.choice([(["pakistan", "our", "country"], "Pakistan is our country"), (["pakistan", "beautiful", "country"], "Pakistan is a beautiful country"),
                            (["we", "pakistan", "love"], "we love Pakistan"), (["islamabad", "pakistan", "capital"], ""),
                            (["pakistan", "in", "four@numbers", "province"], "there are four provinces in Pakistan")])
            if not k[1]:
                raise Skip
            return "place.pakistan", list(k[0]) + w.cop3(), S_(k[1]), "statement"
        a = w.g.choice([("far", "far away"), ("big", "big"), ("beautiful", "beautiful")])
        return "place.country_adj", [c, a[0]] + w.cop3(), S_(f"{lex.name(c)} is {a[1]}"), "statement"
    if v == "visit":
        s = w.subject()
        l = w.g.pick("LANDMARK")
        c = w.g.choice(["want", "past", "fut"], [4, 4, 4])
        le = lex.np(l, "the")
        if c == "want":
            return "place.want_visit", s.keys + [l, "see", "want"], S_(f"{s.en} {s.pres('want')} to see {le}"), "statement"
        if c == "past":
            return "place.saw", ["yesterday"] + s.keys + [l, "see"], S_(f"{s.en} saw {le} yesterday"), "statement"
        return "place.will_visit", ["tomorrow"] + s.keys + [l, "visit"] + w.fut(s), S_(f"{s.en} will visit {le} tomorrow"), "statement"
    if v == "capital":
        raise Skip
    o = w.pron("you he she they")
    return "place.where_from", o.keys + ["where", "from"] + w.cop(o), Q_(f"where {o.be()} {o.en} from"), "question"


@T("family", 9)
def t_family(w: Writer):
    lex = w.lex
    o = w.pron("i you we he she")
    v = w.g.choice(["this_is", "love", "two_kin", "kin_city", "name", "older", "with"], [5, 4, 5, 4, 0, 3, 3])
    if v == "this_is":
        k = w.g.pick("FAMILY")
        d = w.g.choice([("this", "this"), ("that", "that")])
        return "family.this_is", [d[0]] + w.poss_keys(o, k) + [k] + w.cop3(), S_(f"{d[1]} is {o.poss_en} {lex.en(k)}"), "statement"
    if v == "love":
        k = w.g.pick("FAMILY")
        vb = w.g.choice([("love", "love"), ("miss", "miss"), ("respect", "respect"), ("help", "help")], [5, 2, 2, 3])
        return "family.love", o.keys + w.poss_keys(o, k) + [k, vb[0]], S_(f"{o.en} {o.pres(vb[1])} {o.poss_en} {lex.en(k)}"), "statement"
    if v == "two_kin":
        a, b = w.g.pick("FAMILY"), w.g.pick("FAMILY")
        if a == b or lex.en(a) == lex.en(b):
            raise Skip
        w.kin_ok(o, a)
        w.kin_ok(o, b)
        s = P(w.poss_keys(o, a) + [a, "and", b], f"{o.poss_en} {lex.en(a)} and {lex.en(b)}", "3", True)
        p = w.g.pick("PLACE_GO")
        c = w.g.choice(["go", "in", "adj"], [5, 3, 3])
        to = "home" if p == "house" else "to " + lex.np(p, "the")
        if c == "go":
            return "family.and_go", s.keys + [p, "go"], S_(f"{s.en} go {to}"), "statement"
        if c == "in":
            return "family.and_in", s.keys + [p, "in"] + w.cop(s), S_(f"{s.en} are {'at home' if p == 'house' else 'in ' + lex.np(p, 'the')}"), "statement"
        ad = w.g.pick("ADJ_FEEL")
        return "family.and_adj", s.keys + [ad] + w.cop(s), S_(f"{s.en} are {w.en(ad)}"), "statement"
    if v == "kin_city":
        s = w.kin(owner=o)
        c = w.g.pick("CITY")
        return "family.lives_in", s.keys + [c, "in", "live"], S_(f"{s.en} lives in {lex.name(c)}"), "statement"
    if v == "older":
        a = w.g.choice(["brother", "sister", "friend female", "cousin"])
        ad = w.g.choice([("old", "older"), ("young", "younger"), ("tall", "taller"), ("strong", "stronger"), ("smart", "smarter"), ("big", "bigger")])
        if o.keys != ["i"] and False:
            raise Skip
        if a == "brother" and ad[0] == "young" and o.keys == ["i"]:
            raise Skip      # "my brother is younger than me" is a real test sentence
        return "family.than", w.poss_keys(o, a) + [a] + o.obj_keys + ["than", ad[0]] + w.cop3(), S_(f"{o.poss_en} {lex.en(a)} is {ad[1]} than {o.obj_en}"), "statement"
    s = w.kin(owner=o)
    a = w.g.choice([("play game", "play"), ("study", "study"), ("eat", "eat"), ("work", "work"), ("talk", "talk"), ("walk", "walk")])
    return "family.with", o.keys + s.keys + ["with", a[0]], S_(f"{o.en} {o.pres(a[1])} with {s.en}"), "statement"


@T("generic.object", 30)
def t_gen_object(w: Writer):
    lex = w.lex
    k = w.g.pick("GEN_OBJECT")
    e = lex.name(k)
    the = e if e.startswith("the ") else "the " + e
    v = w.g.choice(["this", "where", "need", "give", "bring", "here", "adj", "price", "see", "not", "want", "show", "what"],
                   [6, 6, 4, 1.5, 1.5, 3, 5, 1.5, 3, 2, 2, 1, 4])
    name = f"generic.object.{v}"
    if v == "this":
        d = w.g.choice([("this", "this"), ("that", "that")])
        return name, [d[0], k] + w.cop3(), S_(f"{d[1]} is {the}"), "statement"
    if v == "where":
        return name, [k, "where"] + w.cop3(), Q_(f"where is {the}"), "question"
    if v == "need":
        s = w.subject()
        return name, s.keys + [k, "need"], S_(f"{s.en} {s.pres('need')} {the}"), "statement"
    if v == "want":
        s = w.subject()
        return name, s.keys + [k, "want"], S_(f"{s.en} {s.pres('want')} {the}"), "statement"
    if v == "give":
        return name, ["me", k, "give"], S_(f"give me {the}"), "command"
    if v == "bring":
        return name, [k, "bring"], S_(f"bring {the}"), "command"
    if v == "here":
        h = w.g.choice([("here", "here"), ("there", "there")])
        if w.g.chance(0.3):
            return name + "_not", [k, h[0], "not"] + w.cop3(), S_(f"{the} is not {h[1]}"), "negative"
        return name, [k, h[0]] + w.cop3(), S_(f"{the} is {h[1]}"), "statement"
    if v == "adj":
        a = w.g.choice([("expensive", "expensive"), ("cheap", "cheap"), ("new", "new"), ("old", "old"), ("good", "good"), ("big", "big"),
                        ("useful", "useful"), ("necessary", "important"), ("beautiful", "beautiful"), ("different", "different")])
        return name, ["this", k, a[0]] + w.cop3(), S_(f"this {e} is {a[1]}"), "statement"
    if v == "price":
        return name, [k, "price", "what"] + w.cop3(), Q_(f"what is the price of {the}"), "question"
    if v == "see":
        return name, ["you", k, "see"], Q_(f"do you see {the}"), "question"
    if v == "not":
        return name, ["this", k, "not"] + w.cop3(), S_(f"this is not {the}"), "negative"
    if v == "show":
        return name, ["me", k, "show"], S_(f"show me {the}"), "command"
    return name, [k, "what"] + w.cop3(), Q_(f"what is {a_an(e) if lex.ntype(k) == 'count' else e}"), "question"


@T("generic.topic", 18)
def t_gen_topic(w: Writer):
    lex = w.lex
    k = w.g.pick("GEN_TOPIC")
    e = lex.name(k)
    v = w.g.choice(["explain", "learn", "what", "not_understand", "know", "read", "tell", "important", "think"], [5, 5, 5, 4, 3, 3, 3, 0, 2])
    name = f"generic.topic.{v}"
    if v == "explain":
        return name, ["teacher", k, "explain"], S_(f"the teacher explains {e}"), "statement"
    if v == "learn":
        t = w.g.choice([("today", "today"), ("tomorrow", "tomorrow")])
        return name, [t[0], "we", k, "about", "learn"], S_(f"{t[1]} we learn about {e}"), "statement"
    if v == "what":
        return name, [k, "what"] + w.cop3(), Q_(f"what is {e}"), "question"
    if v == "not_understand":
        return name, w.neg(["i", k], ["understand"]), S_(f"I do not understand {e}"), "negative"
    if v == "know":
        return name, ["you", k, "about", "know"], Q_(f"do you know about {e}"), "question"
    if v == "read":
        s = w.subject()
        return name, s.keys + [k, "about", "read"], S_(f"{s.en} {s.pres('read')} about {e}"), "statement"
    if v == "tell":
        return name, ["me", k, "about", "tell"], S_(f"tell me about {e}"), "command"
    if v == "important":
        return name, [k, "necessary"] + w.cop3(), S_(f"{e} is important"), "statement"
    s = w.subject()
    return name, s.keys + [k, "about", "think"], S_(f"{s.en} {s.pres('think')} about {e}"), "statement"


@T("generic.place", 6)
def t_gen_place(w: Writer):
    lex = w.lex
    k = w.g.pick("GEN_PLACE")
    e = " ".join(x if x in ("e", "of", "ul") else x.capitalize() for x in lex.en(k).split())
    v = w.g.choice(["where", "go", "far", "from", "see", "live", "know"], [5, 5, 3, 3, 3, 3, 2])
    name = f"generic.place.{v}"
    if v == "where":
        return name, [k, "where"] + w.cop3(), Q_(f"where is {e}"), "question"
    if v == "far":
        return name, [k, "far"] + w.cop3(), S_(f"{e} is far"), "statement"
    if v == "know":
        return name, ["you", k, "about", "know"], Q_(f"do you know about {e}"), "question"
    s = w.subject()
    if v == "go":
        return name, s.keys + [k, "go", "want"], S_(f"{s.en} {s.pres('want')} to go to {e}"), "statement"
    if v == "from":
        return name, s.keys + [k, "from"] + w.cop(s), S_(f"{s.en} {s.be()} from {e}"), "statement"
    if v == "see":
        return name, ["yesterday"] + s.keys + [k, "see"], S_(f"{s.en} saw {e} yesterday"), "statement"
    return name, s.keys + [k, "in", "live"], S_(f"{s.en} {s.pres('live')} in {e}"), "statement"


@T("generic.adjective", 6)
def t_gen_adj(w: Writer):
    a = w.g.pick("ADJ_GENERIC")
    ae = w.en(a)
    d = w.g.choice([("this", "this"), ("that", "that"), ("it", "it")])
    v = w.g.choice(["plain", "very", "neg", "yn"], [6, 3, 3, 3])
    if v == "plain":
        return "generic.adjective", [d[0], a] + w.cop3(), S_(f"{d[1]} is {ae}"), "statement"
    if v == "very":
        return "generic.adjective.very", [d[0], "very", a] + w.cop3(), S_(f"{d[1]} is very {ae}"), "statement"
    if v == "neg":
        return "generic.adjective.neg", [d[0], a, "not"] + w.cop3(), S_(f"{d[1]} is not {ae}"), "negative"
    return "generic.adjective.q", (["what"] if w.style == "hfad" else []) + [d[0], a] + w.cop3(), Q_(f"is {d[1]} {ae}"), "question"


@T("generic.profession", 5)
def t_gen_prof(w: Writer):
    k = w.g.pick("PROF_ALL")
    e = w.en(k)
    v = w.g.choice(["that_man", "what_do", "who", "meet", "come"], [5, 4, 3, 3, 3])
    if v == "that_man":
        m = w.g.choice([("man", "man"), ("woman", "woman")], [3, 1])
        return "generic.profession.is", ["that", m[0], k] + w.cop3(), S_(f"that {m[1]} is {a_an(e)}"), "statement"
    if v == "what_do":
        return "generic.profession.what_do", w.wh([k], "what", ["work", "do"]), Q_(f"what work does {a_an(e)} do"), "question"
    if v == "who":
        return "generic.profession.who", [k, "who"] + w.cop3(), Q_(f"who is the {e}"), "question"
    s = w.subject()
    if v == "meet":
        return "generic.profession.meet", ["yesterday"] + s.keys + [k, "meet"], S_(f"{s.en} met {a_an(e)} yesterday"), "statement"
    return "generic.profession.came", ["today", k, "come"], S_(f"the {e} came today"), "statement"


@T("short", 120)
def t_short(w: Writer):
    """Two- and three-sign utterances."""
    lex = w.lex
    v = w.g.choice(["adj_noun", "my_noun", "this_noun", "num_noun", "very_adj", "verb_not", "noun_adj", "verb_now", "where_noun", "greet",
                    "yes_no", "kin_adj", "want_noun"], [5, 5, 5, 5, 2, 3, 6, 4, 5, 2, 2, 5, 4])
    if v == "adj_noun":
        k, c = a_thing(w)
        a = thing_adj(w, k, c)
        e = f"{w.en(a)} {lex.name(k)}"
        return "short.adj_noun", [a, k], S_(a_an(e) if lex.ntype(k) == "count" else e), "statement"
    if v == "my_noun":
        k = w.g.pick(w.g.choice(["CLASS_THING", "FAMILY", "HOUSE_THING", "CLOTHES", "PET"], [5, 5, 2, 2, 1]))
        o = w.pron("i we you")
        return "short.my_noun", w.poss_keys(o, k) + [k], S_(f"{o.poss_en} {lex.name(k)}"), "statement"
    if v == "this_noun":
        k, c = a_thing(w)
        d = w.g.choice([("this", "this", "these"), ("that", "that", "those")])
        return "short.this_noun", [d[0], k], S_(f"{d[2] if lex.ntype(k) == 'plural' else d[1]} {lex.name(k)}"), "statement"
    if v == "num_noun":
        n = w.g.pick("NUM_SMALL")
        k = w.g.pick(w.g.choice(["CLASS_THING", "FRUIT", "PET", "FARM_ANIMAL", "PERSON_N", "VEHICLE", "HOUSE_THING"], [5, 3, 2, 2, 3, 1, 2]))
        if lex.ntype(k) != "count":
            raise Skip
        return "short.num_noun", [n, k], S_(f"{lex.en(n)} {lex.plural_en(k)}"), "statement"
    if v == "very_adj":
        a = w.g.pick(w.g.choice(["ADJ_FEEL", "ADJ_TRAIT", "ADJ_THING"]))
        if w.g.chance(0.4):
            return "short.adj_not", [a, "not"], S_(f"not {w.en(a)}"), "negative"
        return "short.very_adj", ["very", a], S_(f"very {w.en(a)}"), "statement"
    if v == "verb_not":
        f = w.g.choice([x for x in w.lex.verbs if x["imp"] and not x["obj"]])
        if w.g.chance(0.5):
            return "short.dont_verb", ["not", f["key"]] if w.g.chance(0.8) else [f["key"], "not"], S_(f"do not {f['en']}"), "command"
        return "short.you_verb", ["you", f["key"]], S_(f"you {f['en']}"), "command"
    if v == "noun_adj":
        k, c = a_thing(w)
        a = thing_adj(w, k, c)
        be = "are" if lex.ntype(k) == "plural" else "is"
        return "short.noun_adj_no_is", [k, a], S_(f"{lex.np(k, 'the')} {be} {w.en(a)}"), "statement"
    if v == "verb_now":
        f = w.g.choice([x for x in w.lex.verbs if x["imp"] and not x["obj"]])
        t = w.g.choice([("now", "now"), ("again", "again"), ("here", "here"), ("tomorrow", "tomorrow"), ("together", "together"),
                        ("slow", "slowly"), ("fast@adjectives", "fast")])
        return "short.verb_adverb", [t[0], f["key"]], S_(f"{f['en']} {t[1]}"), "command"
    if v == "where_noun":
        k = w.g.pick(w.g.choice(["CLASS_THING", "HOUSE_THING", "PLACE_GO", "FAMILY", "LOSABLE"], [4, 3, 3, 3, 2]))
        if k in lex.members["FAMILY"]:
            return "short.where_kin", [k, "where"], Q_(f"where is {cap(lex.en(k)) if k in ('mother', 'father') else 'the ' + lex.en(k)}"), "question"
        return "short.where_noun", [k, "where"], Q_(f"where is {lex.np(k, 'the')}"), "question"
    if v == "greet":
        g_ = w.g.choice([(["hello", "teacher"], "hello, teacher"), (["hello", "friend female"], "hello, friend"), (["thank you", "teacher"], "thank you, teacher"),
                         (["goodbye", "friend female"], "goodbye, friend"), (["goodbye", "teacher"], "goodbye, teacher"), (["hello", "mother"], "hello, Mother"),
                         (["thank you", "mother"], "thank you, Mother"), (["thank you", "doctor"], "thank you, doctor"), (["welcome", "guests"], "welcome, guests"),
                         (["thank you", "friend female"], "thank you, friend"), (["hello", "children"], "hello, children"),
                         (["sorry", "teacher"], "sorry, teacher"), (["sorry", "mother"], "sorry, Mother"), (["congratulations", "friend female"], "congratulations, friend")])
        return "short.greeting", list(g_[0]), S_(g_[1]), "statement"
    if v == "yes_no":
        a = w.g.choice([(["yes", "i", "ready"], "yes, I am ready"), (["no", "i", "ready", "not"], ""), (["yes", "i", "understand"], "yes, I understand"),
                        (["yes", "i", "come"], "yes, I am coming"), (["yes", "teacher"], "yes, teacher"), (["yes", "this", "right correct"], "yes, this is right"),
                        (["not", "this", "wrong"], "no, this is wrong"), (["yes", "i", "know"], "yes, I know"), (["yes", "we", "ready"], "yes, we are ready"),
                        (["yes", "i", "want"], "yes, I want it"), (["yes", "i", "like"], "yes, I like it"), (["yes", "please"], "yes, please")])
        if not a[1]:
            raise Skip
        return "short.yes_no", list(a[0]), S_(a[1]), "statement"
    if v == "kin_adj":
        k = w.g.pick(w.g.choice(["FAMILY", "PERSON_N"], [3, 2]))
        a = w.g.pick("ADJ_FEEL" if w.g.chance(0.6) else "ADJ_TRAIT")
        e = cap(lex.en(k)) if k in ("mother", "father", "papa") else "the " + lex.en(k)
        if w.g.chance(0.5):
            return "short.person_adj_no_is", [k, a], S_(f"{e} is {w.en(a)}"), "statement"
        return "short.person_very_adj", [k, "very", a], S_(f"{e} is very {w.en(a)}"), "statement"
    k = w.g.pick(w.g.choice(["DISH", "DRINK", "FRUIT", "CLASS_THING"], [4, 3, 2, 3]))
    vb = w.g.choice([("want", "want"), ("need", "need")])
    if w.g.chance(0.4):
        return "short.you_want_q", ["you", k, vb[0]], Q_(f"do you {vb[1]} {lex.np(k, 'a')}"), "question"
    return "short.i_want", ["i", k, vb[0]], S_(f"I {vb[1]} {lex.np(k, 'a')}"), "statement"


# ------------------------------------------------------------------------------------------------ the writer
SELF_Q = ("Am I ", "Do I ", "Did I ", "Are we ", "Do we ")
LENGTH_SHARES = {2: 0.06, 3: 0.15, 4: 0.20, 5: 0.21, 6: 0.17, 7: 0.11, 8: 0.07, 9: 0.03}


def make(w: Writer, fn) -> dict | None:
    """One try of one template: a record with `keys` and `missing` (keys we have no sign for), or None."""
    w.begin()
    try:
        name, keys, en, kind = fn(w)
    except Skip:
        return None
    if kind == "question" and en.startswith(SELF_Q):
        return None
    missing = [k for k in keys if k not in w.lex.usable]
    return {"keys": keys, "english": en, "template": name + w.tag, "kind": kind, "style": w.style, "missing": missing}


def finish(w: Writer, rec: dict) -> dict:
    return {"lemmas": [w.vocab.lemma(k) for k in rec["keys"]], "english": rec["english"], "template": rec["template"],
            "kind": rec["kind"], "style": rec["style"]}


def raw_stream(w: Writer, blocked: Counter | None = None, blocked_tpl: dict | None = None, seen_blocked: set | None = None):
    names = [t[0] for t in TEMPLATES]
    wts = [t[1] for t in TEMPLATES]
    fns = {t[0]: t[2] for t in TEMPLATES}
    while True:
        rec = make(w, fns[w.g.choice(names, wts)])
        if rec is None:
            continue
        if rec["missing"]:
            if blocked is not None:
                miss = sorted(set(rec["missing"]))
                key = hash((tuple(rec["keys"])))
                if seen_blocked is None or key not in seen_blocked:
                    if seen_blocked is not None and len(seen_blocked) < 1_200_000:
                        seen_blocked.add(key)
                    for m in miss:
                        blocked[(m, len(miss) == 1)] += 1
                        if blocked_tpl is not None:
                            blocked_tpl.setdefault(m, set()).add(rec["template"])
            continue
        yield finish(w, rec)


def iter_sentences(seed: int | str = 0, vocabulary: sv.Vocab | None = None, function_words: str = "mixed",
                   hfad_share: float = 0.25, length_shares: dict[int, float] | None = LENGTH_SHARES, blocked: Counter | None = None,
                   blocked_tpl: dict | None = None, seen_blocked: set | None = None):
    """Endless stream of sentence records (repeats possible, nothing kept in memory): for training on the fly.
    `vocabulary`: a sent_vocab.Vocab (default: load_vocab(), i.e. the word table when it exists).
    `length_shares`: thin the stream so that the lengths come out in these shares (None = as generated)."""
    vocab = vocabulary or sv.load_vocab()
    keep: dict[int, float] = {}
    if length_shares:
        nat: Counter = Counter()
        scout = raw_stream(Writer(vocab, f"{seed}-lengths", function_words, hfad_share))
        for _ in range(30000):
            nat[len(next(scout)["lemmas"])] += 1
        ratio = {n: length_shares[n] / (nat[n] / 30000) for n in length_shares if nat[n]}
        top = max(ratio.values())
        keep = {n: r / top for n, r in ratio.items()}
    coin = sc.random.Random(f"{seed}-thin")
    for rec in raw_stream(Writer(vocab, seed, function_words, hfad_share), blocked, blocked_tpl, seen_blocked):
        if keep and coin.random() >= keep.get(len(rec["lemmas"]), 0.0):
            continue
        if not keep and not (2 <= len(rec["lemmas"]) <= 9):
            continue        # without length shares: still only 2 to 9 signs
        yield rec


def iter_coverage(seed: int | str = 0, vocabulary: sv.Vocab | None = None, per_key: int = 4, tries: int = 40,
                  function_words: str = "mixed", hfad_share: float = 0.25):
    """Sentences that put every word of every class into a template that can take it."""
    vocab = vocabulary or sv.load_vocab()
    scout = Writer(vocab, f"{seed}-scout", function_words, hfad_share)
    uses: dict[str, list] = {}
    for name, _wt, fn in TEMPLATES:
        seen = set()
        for _ in range(1500 if name == "act" else 400):
            scout.begin()
            try:
                fn(scout)
            except Skip:
                pass
            seen.update(scout.g.picked)
        for c in seen:
            uses.setdefault(c, []).append(fn)
    w = Writer(vocab, f"{seed}-coverage", function_words, hfad_share)
    done: set[str] = set()
    for cls in sorted(uses, key=lambda c: len(w.lex.bags[c])):
        for key in w.lex.bags[cls].items:
            if key in done or key not in w.lex.usable:
                continue
            got = 0
            for i in range(tries):
                if got >= per_key:
                    break
                fn = uses[cls][i % len(uses[cls])]
                w.g.force = (cls, key)
                rec = make(w, fn)
                w.g.force = None
                if rec is None or rec["missing"] or key not in rec["keys"]:
                    continue
                got += 1
                yield finish(w, rec)
            if got:
                done.add(key)


def capacity(vocab: sv.Vocab, samples: int = 3000) -> dict[str, float]:
    """Rough number of different sentences per template family (mean product of the option counts on random
    paths with uniform choices; paths that need a missing word count as zero)."""
    out = {}
    for name, _wt, fn in TEMPLATES:
        w = Writer(vocab, f"capacity-{name}")
        w.g.uniform = True
        tot = 0.0
        for _ in range(samples):
            rec = make(w, fn)
            if rec is not None and not rec["missing"]:
                tot += w.g.space
        out[name] = tot / samples
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "data" / "sentences" / "psl_sentences_v0.jsonl"))
    ap.add_argument("--function-words", choices=["mixed", "none", "all"], default="mixed")
    ap.add_argument("--hfad-share", type=float, default=0.25)
    ap.add_argument("--own-vocab", action="store_true", help="ignore psl_word_table.csv")
    ap.add_argument("--no-single-word-test-entries", action="store_true",
                    help="do not use the one-word entries of the dictionary's `sentences` category as words")
    ap.add_argument("--max-tries", type=int, default=0)
    ap.add_argument("--test-csv", default=str(ROOT / "data" / "manifests" / "psl_real_sentences_test.csv"))
    args = ap.parse_args(argv)
    vocab = sv.load_vocab(ROOT, prefer_table=not args.own_vocab, single_word_sentence_entries=not args.no_single_word_test_entries)
    ban = sc.BanList(ROOT)

    def lemma_of(gloss: str) -> str:
        k = vocab.gloss_key.get(gloss)
        return vocab.lemma(k) if k else "?" + gloss

    for r in ban.rows:
        if r["signs"]:
            ban.add_token_seq(tuple(lemma_of(g) for g in r["signs"]))
    ban.write_csv(Path(args.test_csv), lemma_of)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    watch = {r["id"]: tuple(lemma_of(g) for g in r["signs"]) for r in ban.rows if r["signs"]}
    sink = sc.SentenceSink(out, ban, watch=watch, min_len=2, max_len=9)
    n_cov = 0
    for rec in iter_coverage(args.seed, vocab, function_words=args.function_words, hfad_share=args.hfad_share):
        n_cov += sink.add(rec)
    blocked: Counter = Counter()
    blocked_tpl: dict = {}
    cap_len = {n: int(round(s * args.n)) + 1 for n, s in LENGTH_SHARES.items()}
    tries, over, max_tries = 0, 0, args.max_tries or args.n * 12
    last_n, stall = 0, 0
    for rec in iter_sentences(args.seed, vocab, args.function_words, args.hfad_share, blocked=blocked, blocked_tpl=blocked_tpl,
                              seen_blocked=set()):
        tries += 1
        n_len = len(rec["lemmas"])
        if sink.by_len[n_len] >= cap_len.get(n_len, 0):
            over += 1
        else:
            sink.add(rec)
        if tries % 50000 == 0:
            if sink.n - last_n < 5000:      # some length cannot be filled: let the other lengths grow
                stall += 1
                cap_len = {n: int(c * 1.08) + 1 for n, c in cap_len.items()}
            last_n = sink.n
        if sink.n >= args.n or tries >= max_tries:
            break
    sink.close()
    st = sink.stats()
    lex = Lex(vocab)
    lemma_signers = vocab.lemma_signers()
    used = set(sink.tokens)
    in_class = {vocab.lemma(k) for m in lex.members.values() for k in m if k in lex.usable} | \
        {vocab.lemma(f["key"]) for f in lex.verbs if f["key"] in lex.usable}
    all_lemmas = set(lemma_signers)
    cap_est = capacity(vocab)
    one = {m: c for (m, single), c in blocked.items() if single}
    more = {m: c for (m, single), c in blocked.items() if not single}
    st.update({
        "file": out.name, "seed": args.seed, "vocabulary_mode": vocab.mode, "vocabulary_notes": vocab.notes,
        "function_words": args.function_words, "hfad_share": args.hfad_share,
        "sentences_from_the_coverage_pass": n_cov, "candidates_drawn": tries, "skipped_because_length_full": over,
        "length_caps_raised_times": stall,
        "length_shares_wanted": {str(k): v for k, v in LENGTH_SHARES.items()},
        "by_length_share": {str(k): round(v / max(1, sink.n), 4) for k, v in sorted(sink.by_len.items())},
        "vocabulary_lemmas": len(all_lemmas), "lemmas_used": len(used & all_lemmas),
        "lemmas_in_a_class_or_frame": len(in_class),
        "lemmas_never_used": sorted(all_lemmas - used),
        "lemmas_in_fewer_than_3_sentences": sorted(k for k in used if sink.sent_with[k] < 3),
        "lexicon_words_not_in_vocabulary_unmarked": {k: v for k, v in sorted(lex.unknown.items())},
        "capacity_estimate_by_template_family": {k: float(f"{v:.4g}") for k, v in sorted(cap_est.items(), key=lambda x: -x[1])},
        "capacity_estimate_total": float(f"{sum(cap_est.values()):.4g}"),
        "blocked_by_one_missing_word": dict(sorted(one.items(), key=lambda x: -x[1])),
        "blocked_with_other_missing_words": dict(sorted(more.items(), key=lambda x: -x[1])),
        "blocked_templates": {m: sorted(t) for m, t in sorted(blocked_tpl.items())},
        "lemma_sentence_counts_file": out.stem + "_lemma_counts.json",
    })
    with open(out.with_name(out.stem + "_stats.json"), "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=1)
    with open(out.with_name(out.stem + "_lemma_counts.json"), "w", encoding="utf-8") as f:
        json.dump({k: [sink.tokens[k], sink.sent_with[k], lemma_signers.get(k, 0)] for k in sorted(sink.tokens)}, f, ensure_ascii=False)
    print(f"wrote {sink.n} sentences ({tries} candidates, {sink.dups} repeats, removed {dict(sink.removed)}); vocabulary {vocab.mode}")
    print(f"lemmas used {len(used & all_lemmas)} of {len(all_lemmas)}; capacity estimate {st['capacity_estimate_total']:.3g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
