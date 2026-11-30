# PSL sentence writer: report (v0)

Written by `scripts/psl_sent/sent_report.py`. Numbers come from the stats files of the two runs; the paragraphs marked *(writer's note)* are the judgement of the model that wrote the generator, not measurements.

## 1. What was made

| file | what | sentences |
|---|---|---|
| `data/sentences/psl_sentences_v0.jsonl` | all usable words (vocabulary: word_table) | 1,000,000 |
| `data/sentences/psl_sentences_hfad_v0.jsonl` | HFAD signs only, tokens are HFAD glosses, Urdu agreement | 50,000 |
| `data/manifests/psl_real_sentences_test.csv` | the real sentences (ban list) | 239 |
| `data/manifests/fesf_sentence_keywords.csv` | keyword guess for the 225 psl.org.pk sentences | 225 |

## 2. How the writer works

1. **Words.** `sent_vocab.py` loads the vocabulary (the word table when it exists, else it builds one from the dictionary index, the HFAD index and the match table). Letters, brand names, famous people and the real sentences are left out.
2. **Word classes.** `sent_lexicon.py` sorts the words by hand into classes (family, places, foods, animals, school things, body parts, illnesses, feelings ...) and gives common words a bigger weight. This is ordinary world knowledge.
3. **Frames.** `sentences.py` has a table of verbs with what they take (eat + a food, wear + clothes, play + a game ...) and about 25 groups of hand-written sentence patterns (who is what, where things are, numbers and time, weather, health, classroom talk, family, animals, places, giving, people as objects, short phrases). Rare technical words enter through a few general frames ("this is the X", "where is the X", "the teacher explains X").
4. **Each pattern makes several kinds of sentence**: statement, negative, question (yes / no, what, who, when, where, why), command, want / need / should, yesterday / tomorrow.
5. **Order of the signs**: see section 6. **Function words**: 25 % of the sentences are written in the "hfad" style with is / am / are, ga / gi / gy, tha / thi / thy, ka / ki; the rest are bare.
6. **Coverage pass**: first every word of every class is forced into a pattern that can take it (up to 4 sentences); then sentences are drawn at random by weight, repeats are dropped (8-byte hash set), the length table is steered towards the wanted shares, and sentences equal to a real test sentence are thrown away.
7. **Streaming**: `iter_sentences(seed, vocabulary=...)` in both scripts yields sentences without end and keeps nothing in memory (repeats are possible there; the file writer removes them).

## 3. Numbers of the full-vocabulary file

- sentences: **1,000,000** different lemma sequences, file size 192 MB; 5,249,684 signs in all
- candidates drawn: 1,958,873; repeats skipped: 570,618; skipped because that length was full: 405,564; length caps raised 2 time(s)
- from the coverage pass: 15,957
- by kind: {'statement': 656844, 'negative': 180100, 'question': 130819, 'command': 32237}
- by style: {'bare': 661145, 'hfad': 338855}
- by length: 2 signs: 32,534 (3.2 %), 3 signs: 109,485 (10.9 %), 4 signs: 216,810 (21.7 %), 5 signs: 228,001 (22.8 %), 6 signs: 184,760 (18.5 %), 7 signs: 119,623 (12.0 %), 8 signs: 76,088 (7.6 %), 9 signs: 32,699 (3.3 %)
- vocabulary: 6,256 lemmas; used in at least one sentence: **5,404**; in fewer than 3 sentences: 64; never used: **852**
- rough number of different sentences the patterns can make (see `capacity` in the code; an estimate, not a count): **2.01e+09**

Never-used lemmas by dictionary category (full list in the stats file, key `lemmas_never_used`): verbs 295, hfad 139, adjectives 58, adverbs 53, textile 24, transport 24, arts 23, science 18, prepositions 16, computer 16, automobile 15, islamic-signs 14, pronouns 12, health-medical-care 12, sports-games 12, family-marriage 11, media 10, banking 9, classroom 8, holidays-celebrations 7, mathematics 7, military 7, beauty 6, vocational 6, calendar-time 5.
Reasons: verbs without a hand-written frame (the largest group), adverbs and prepositions that need their own grammar, road-sign phrases and other whole-phrase labels, Urdu verb forms of HFAD that the full file does not use, and words listed in `GENERIC_EXCLUDE`.

### The 20 patterns that made the most sentences

| pattern | sentences | share |
|---|---|---|
| like.but | 53,545 | 5.4 % |
| act.habit | 47,396 | 4.7 % |
| act.fut | 41,934 | 4.2 % |
| act.past | 30,752 | 3.1 % |
| act.decl | 29,895 | 3.0 % |
| give.fut | 26,251 | 2.6 % |
| act.neg | 25,684 | 2.6 % |
| act.fut_neg | 20,151 | 2.0 % |
| go.fut | 19,236 | 1.9 % |
| give.past | 18,842 | 1.9 % |
| act.yn | 18,749 | 1.9 % |
| like.more | 18,028 | 1.8 % |
| go.habit | 17,814 | 1.8 % |
| act.want | 17,048 | 1.7 % |
| act.because | 16,934 | 1.7 % |
| like.and | 16,569 | 1.7 % |
| go.past | 13,396 | 1.3 % |
| give.decl | 12,264 | 1.2 % |
| act.past_neg | 12,204 | 1.2 % |
| act.should | 10,629 | 1.1 % |

### The 30 most frequent lemmas

no (253,808), you (251,152), mine [pronouns] (247,403), like (161,400), in (157,573), that (144,123), go (129,160), tomorrow (121,376), our (120,302), yesterday (105,536), i (me) (91,441), with (65,459), is (65,259), want (55,944), but (53,545), we (53,330), mother (51,866), father (51,144), teacher (49,114), friend (48,529), give (45,225), brother (42,510), sister (42,357), and (37,374), ga (32,956), come (32,311), this (32,198), what (32,184), to (29,222), ka (28,623)

## 4. Numbers of the HFAD-only file

- sentences: **50,000**; signs used: **775 of 775**; never used: none
- by length: 2 signs: 6,244 (12.5 %), 3 signs: 7,751 (15.5 %), 4 signs: 8,001 (16.0 %), 5 signs: 8,001 (16.0 %), 6 signs: 7,501 (15.0 %), 7 signs: 6,751 (13.5 %), 8 signs: 5,751 (11.5 %)
- by kind: {'statement': 32964, 'question': 6815, 'command': 5324, 'negative': 4897}
- signs in fewer than 5 sentences (26): 10000000, alayhe-assallam, antonym, came-and-went, china-clay, christian, clay, collection, continent, desire, emergency, ethnicity, eve(first-woman), fate, grave(burial), heaven, hell, jihad, monotheism, penalty, reward(spiritual), satan, shadow, society, spring(water-basin), verse(quran)
- rough number of different sentences the patterns can make: **9.44e+09** (dominated by the giving pattern: giver x receiver x thing)
- candidates drawn 594,525; repeats 106,873; removed as test sentences {'same_words': 4, 'same_english': 3}

## 5. Test hygiene

Real sentences in the ban list: 239 (225 psl.org.pk, 14 HFAD, of which 11 with a sign list).
A written sentence is thrown away when (1) its sign sequence equals a real one, (2) its English, lower-cased, without punctuation and articles and with contractions spelled out, equals a real one, or (3) it has the same set of content words as a real one (catches "You are hungry." against "Are you hungry?").

| file | same signs | same English | same words |
|---|---|---|---|
| full vocabulary | 0 | 17 | 16 |
| HFAD only | 0 | 3 | 4 |

Reported, NOT acted on: written sentences that contain a real HFAD test sentence as an unbroken run of signs.

| real sentence | signs | HFAD-only file | full file (as lemmas) |
|---|---|---|---|
| pk-hfad-1_aap-ka-nam-kya(what)-hy | aap ka name what is | 0 | 0 |
| pk-hfad-1_apna(zati)-kam-kro | apna(zati) work kro | 0 | 0 |
| pk-hfad-1_hm(we)-aaein | we aaein | 3 | 0 |
| pk-hfad-1_hm(we)-jaein-gy | we jaein gy | 0 | 0 |
| pk-hfad-1_main(i)-aaun | i(me) aaun | 1 | 1 |
| pk-hfad-1_tm-aao | tm aao | 1 | 0 |
| pk-hfad-1_wo-aaei(came) | that aaei(came) | 0 | 0 |
| pk-hfad-1_wo-aaey | that aaey | 3 | 0 |
| pk-hfad-1_wo-aaia(came) | that aaia(came) | 0 | 0 |
| pk-hfad-1_wo-gia-tha | that gia tha | 0 | 0 |
| hfad_synthetic_1 | me 1 apple give | 0 | 0 |

## 6. Grammar assumptions (to be checked by a fluent signer)

- NOBODY who wrote or checked these rules is fluent in PSL. Every rule below is an assumption taken from Urdu grammar, as the project decided ("Urdu-like word order, verb last"). None of them is a finding about how Deaf people in Pakistan sign.
- Order: [time word] subject [place or companion] object verb. Time word first in about 70 % of the sentences that have one, right after the subject in the rest (both are ordinary Urdu).
- Adjective, number and possessive BEFORE the noun (new book, two apples, my mother), as in Urdu. Predicate adjective after the noun (book new = the book is new).
- Negation: the sign for not / no stands just before the verb (Urdu: nahi + verb) in 80 % of the negative sentences of the full file and after the verb in 20 % (pattern name ends in .neg_after). The first brief asked for "after the verb", the later decision was "Urdu order, verb last"; both orders are in the file so that a fluent reviewer can drop one. In the HFAD-only file negation is always before the verb or before is / am / are.
- Question words (what, who, when, where, why, how, which, whose): just before the verb in 70 % (Urdu) and at the very end in 30 % (pattern name ends in .wh_last) in the full file; in sentences without a verb the question word is last (book where). HFAD-only file: always just before the verb or before is / are.
- Yes / no questions: in the bare style the signs are the same as the statement (we assume the face marks the question; the output of a recogniser then cannot tell them apart). In the hfad style and in the HFAD-only file the Urdu question particle kya is written first, using the HFAD sign `what` (its Urdu word list is kya).
- Commands: object + verb, sometimes with you in front; no subject otherwise.
- Tense in the bare style: only the time word (yesterday / tomorrow) carries it; the verb lemma does not change.
- Function words (switch --function-words mixed | none | all, default mixed with --hfad-share 0.25): 75 % bare sentences without copula, possessive particle or tense auxiliary; 25 % "hfad" style with is / am / are at the end of "X is Y" clauses, ga / gi / gy after a future verb, tha / thi / thy after some past verbs, ka / ki after a noun owner (only before about 40 nouns whose Urdu gender the writer knows), and gia / gei / gey, aaia / aaei / aaey for went / came.
- The psl.org.pk dictionary has NO signs for is / am / are, of (ka), will, was, in, at, to, with, and, I, he / she, not. Every one of these comes from HFAD only (3 signers in the word table). Whether fluent PSL signers use them is not known to us; the HFAD school videos do contain them as separate signs.
- Possession: my / our are single signs (lemma `mine [pronouns]`, `our`); "your X" is written `you X` (bare) or `you ka X` (hfad); "his / her X" is `that X` / `that ka X`. "I have two brothers" is written as Urdu does: `mine two brother`. A sign for have does not exist in the vocabulary: sentences that need it are counted for the recording list, not written.
- Place: `X in` after the place (Urdu postposition) for being or doing something somewhere; no postposition for going to a place (i school go).
- HFAD-only file: Urdu agreement of the inflected HFAD forms by person, number and gender of the subject (am / is / are, tha / thi / thy, ga / gi / gy, krta / krti / krty, rha / rhi / rhy / rhin, chuka / chuki / chuky, jaun / jao / jaein / jaey, aaun / aao / aaein / aaey, gia / gei / gey, aaia / aaei / aaey), by gender and number of the possessed noun (mera / meri / mery, tmhara..., hmara..., apna..., ka / ki / ky; the mery / ky form also before a masculine noun followed by a postposition), and by the object after `ny` (dikha / dekhi / dekhy). tum and aap take the plural forms; a speaker `i(me)` is written both as a man and as a woman. Nouns are treated as singular without honorific plural (mera papa office gia), which is colloquial Urdu.
- Urdu noun genders (about 400 nouns in sentences_hfad.py, 40 in sentences.py) were assigned by the writer from the usual Urdu word of each gloss; they were not checked by a native speaker.
- Light verbs in the HFAD-only file: HFAD has no signs for eat, drink, read, write, buy, live, sleep. Actions are therefore built the Urdu way from a noun sign plus a form of karna (work kro, help krta is, wait krein gy), from the single-form verb signs (play, walk, give, find, make, beg, snatch, wake) with rha / chuka / ga, and from dative patterns (me X admire is = I like X; me X of(ki) necessary is = I need X).
- 2-sign "noun + adjective" sentences without is (pattern short.noun_adj_no_is in both files) are NOT Urdu grammar; they were added on request so that short utterances are in the set.
- English text: the plain meaning the writer intended. `that` is rendered he, she or they; articles and plurals are added by rule and are sometimes clumsy for rare technical words.
- Frequency: weights were set by hand (pronouns and family, school, food, everyday verbs high; technical words 1). They are a guess at everyday frequency, not measured from a corpus.

## 7. Sources of the grammar rules and templates

- General Urdu grammar as known to the writer (a language model; not a native signer, not checked by a native Urdu speaker in this session): verb-final order, postpositions, pre-verbal negation and question words, the question particle kya, possessive ka / ki / ke, auxiliaries hai / tha / ga, light verbs with karna, dative experiencers (mujhe ... pasand hai), ergative ne with agreement of the past verb.
- The project's own decisions given in the task: time first, subject, object, verb last, question word late, negation after the verb (first brief); Urdu-like order with the verb last confirmed later by the student.
- The HFAD gloss list (`data/manifests/hfad_index.csv`) and the English and Urdu word lists of each gloss in `pk-dictionary-mapping.json`: which function words and Urdu verb forms exist as signs and what each gloss means (for example make = ban, admire = pasand, necessary = zaroorat, find = dhund, near = nazdeek).
- The psl.org.pk word list (`psl_full_index.csv`) and the match table: which words exist; `psl_word_table.csv` for lemmas and signer counts.
- World knowledge of the writer for the word classes and verb frames (what is a food, who works where).
- HONEST NOTE on the real HFAD sentences (`pk-sentence-mapping.json`, `pk-synthetic-sentence-mapping.json`): the first brief told the writer to read them and take the word order from them, and the writer did read all 14 before the stricter rule arrived ("templates must not come from those sentences"). No template had been written at that time. What the writer had concluded from them (function words such as ka, is, gy, tha are signed; possessive and number stand before the noun; verb last) is the same as general Urdu grammar, and the templates were then written from Urdu grammar and the gloss list. The following templates nevertheless produce the same SHAPE as a real test sentence, because the shape is plain Urdu: subject + come / go form (+ gy / tha) in go.*, come.* (real: we aaein, we jaein gy, i aaun, tm aao, that aaei / aaey / aaia, that gia tha); noun + do-imperative in do.simple (real: apna work kro); recipient + thing + give in give.all (real: me 1 apple give); owner + noun + what + is in cop.who_what / is.this.what (real: aap ka name what is). Steps taken: the exact real sequences are banned; bare 2-sign "pronoun + come form" sentences are not written in the short templates; `name` is not used in the "what is your X" patterns; `apna + work` is not used; "me + number + thing + give" is not written and `apple` is not given to `me`. How many written sentences still contain a real test sentence as an unbroken run of signs is counted in section 5.

## 8. Quality: the writer's own read

- All counts below are the writer reading printed samples (lemma line + English) and marking a sentence BAD when it is not sensible or the English does not match the signs, and AWKWARD when it is understandable but an odd thing to say. One reader (the model that wrote the generator), no second opinion, no fluent signer.
- HFAD-only file, while the frames were being fixed: first trial, 110 random sentences, about 12 bad (11 %); after the first round of fixes, 120 sentences, 9 bad (7.5 %); after the second round, 200 sentences (random, seed 2026), 8 bad (4 %) and 4 awkward (2 %).
- HFAD-only file, last full read: 200 random sentences (seed 424242) of the 50,000-sentence file with the flat length table: 8 bad (4 %), 3 awkward (1.5 %). Examples of bad: "Keep starting the exercise", "When does she respect my father?", "Does the farmer water the fields in the garden", "She will walk for six weeks", "The colour of my picture is blue". Five frame fixes were made for exactly these and the file was written again; the final file was NOT read in full again after those last fixes.
- HFAD-only file, short sentences: 90 of the 2- and 3-sign sentences were read separately. All are understandable; many are arbitrary pairings ("The fighter jet is yellow", "The servant is famous"). The 2-sign set is close to everything the patterns can make, so it contains the odd pairings too.
- Full file, first trial (30,000 sentences, mostly the coverage pass with the general frames for rare words): of about 38 general-frame sentences in a sample of 130, about 12 were odd ("Show me the islamic banking", "What is the price of the interference?"). After that, abstract-looking words were moved to the "teacher explains X" frames and place names to place frames; this part was not counted again.
- Full file, formal read 1: 200 random sentences of the first (stopped) one-million run, coverage pass left out: 10 bad (5 %), 13 awkward (6.5 %). Examples of bad: "That elephant costs sixty rupees", "My boss buys an engine in the book store", "I like table tennises in the morning", "Our tutor will love my sister tomorrow", "Her wife and doctor are in the market". Ten frame fixes followed, then the final run.
- Full file, formal read 2 (the final file, 100 random sentences over the whole file, seed 4242): 6 bad (6 %), 8 awkward (8 %). Bad: "You want the imessage", "People think about pulp", "My father does not read the menu in the library", "I should write a question with my best friend", "I want the vein", "Your uncle likes the Quran more than addition".
- Writer's estimate for the full file: about 86 to 89 % of the sentences are plainly understandable, about 5 to 6 % are not sensible, the rest are understandable but odd. The sentences made by the general frames for rare technical words (66,433 sentences, 6.6 % of the file, patterns named generic.*) are the weakest part.
- Known problems left in the stored full file: (1) 1,337 sentences of the like.and / like.but / like.more patterns compare the Quran or Hadith with other school subjects (counted with grep); they should be removed or the patterns should leave religious texts out. (2) Commands are only 3.2 % of the file, because commands are short and short sentences run out first. (3) 2-sign sentences are 3.3 % and 3-sign sentences 11 % of the file, below the 6 % and 15 % that were asked of the writer: the patterns cannot make more different short sentences without repeating. (4) English articles and plurals for rare words are sometimes wrong ("eats biscuit", "explain computer"). (5) Verbs get random subjects, so some agents are unlikely ("My father will wear a school uniform").
- The coordinator read 45 random lines of an earlier HFAD-only file and called them understandable; three faults were reported (letter signs used as numbers, too few short sentences, "the the") and fixed.

## 9. 60 random sentences of the full file (seed 20261201, not chosen by hand)

| lemmas | English | pattern | style |
|---|---|---|---|
| you fan need | You need a fan. | act.decl | hfad |
| mine [pronouns] daughter and aunt (khala) reading room in | My daughter and aunt are in the reading room. | family.and_in | bare |
| mine [pronouns] husband psychologist is | My husband is a psychologist. | is.person_prof.plain | hfad |
| you grandfather (maternal) burger than birthday cake more like | Your grandfather likes birthday cake more than burger. | like.more | bare |
| tomorrow we beverage drink | We will drink beverage tomorrow. | act.fut | bare |
| you ka friend gilli danda like but billiards no like | Your friend likes gilli danda but not billiards. | like.but | hfad |
| our uncle (chacha) purse take want | Our uncle wants to take the purse. | act.want | hfad |
| mine [pronouns] friend tv see | Does my friend watch TV? | act.yn | bare |
| yesterday you rohri no go | You did not go to Rohri yesterday. | go.past_neg | hfad |
| you bowl hard | Your bowl is hard. | is.thing_adj.plain | bare |
| you brother bird no draw because brother busy | Your brother does not draw a bird because he is busy. | act.because | bare |
| tomorrow i (me) mine [pronouns] neighbour wait | I will wait for my neighbour tomorrow. | person_obj.fut | bare |
| mine [pronouns] mother me pacemaker show | Does my mother show me a pacemaker? | give.q | bare |
| tomorrow mine [pronouns] brothers wife school no go gi | My sister-in-law will not go to the school tomorrow. | go.fut_neg | hfad |
| that motto about read | They read about motto. | generic.topic.read | bare |
| mine [pronouns] daughter english like but carpentry no like | My daughter likes English but not carpentry. | like.but | bare |
| farmer shirt wear | Does the farmer wear a shirt? | act.yn | bare |
| yesterday you school in sign (language) learn | You learned sign language at the school yesterday. | act.past | hfad |
| tomorrow you mother park [buildings-places] in sit | Your mother will sit in the park tomorrow. | act.fut | bare |
| mine [pronouns] uncle (chacha) kitchen in vegetables when cook | When does my uncle cook vegetables in the kitchen? | act.when | hfad |
| you father market from red chilli powder buy | Your father buys red chilli powder from the market. | spice.buy | bare |
| people baraf pani like but snakes and ladders no like | People like baraf pani but not snakes and ladders. | like.but | bare |
| you cake and pizza like | You like cake and pizza. | like.and | bare |
| our daughter in law van in where go | Where does our daughter-in-law go by van? | go.where | hfad |
| i (me) mine [pronouns] cousin with pakistan when go | When do I go to Pakistan with my cousin? | go.when | bare |
| mine [pronouns] father four [numbers] oclock wake up | My father wakes up at four o'clock. | num.at_oclock | hfad |
| tomorrow mine [pronouns] friend name type | My friend will type a name tomorrow. | act.fut | bare |
| principal mine [pronouns] uncle (chacha) grape give | Does the principal give my uncle a grape? | give.q | bare |
| we our mother with travel like | We like to travel with our mother. | act.like | bare |
| that dictionary colorful and new | That dictionary is colorful and new. | is.thing_adj.and | bare |
| tomorrow student hotel in sleep | The student will sleep in the hotel tomorrow. | act.fut | bare |
| you brother in law (sala) swimming learn want | Your brother-in-law wants to learn swimming. | hobby.learn | bare |
| you blue and red like | You like blue and red. | like.and | bare |
| student kitchen in no work because student tired | The student does not work in the kitchen because he is tired. | act.because | bare |
| night mine [pronouns] best friend house in badminton play | My best friend plays badminton at home at night. | act.habit | bare |
| yesterday that washroom aaey | They came to the washroom yesterday. | come.past | hfad |
| that relative and brother reading room in | Her relative and brother are in the reading room. | family.and_in | bare |
| our mother garden in walk like | Our mother likes to walk in the garden. | act.like | bare |
| tomorrow student islamiat understand ga | The student will understand Islamiat tomorrow. | act.fut | hfad |
| daily you crochet do | You do crochet every day. | hobby.daily | hfad |
| tomorrow you mine [pronouns] best friend see | You will see my best friend tomorrow. | person_obj.fut | bare |
| what this lassi good is | Is this lassi good? | is.thing_adj.yn | hfad |
| you you friend with river go | You go to the river with your friend. | go.decl | hfad |
| principal crazy is | The principal is crazy. | is.person_adj.plain | hfad |
| you daughter in law dadi ka khandan about read | Your daughter-in-law reads about dadi ka khandan. | generic.topic.read | hfad |
| mine [pronouns] grandfather (paternal) farmer to umbrella give | Does my grandfather give the farmer an umbrella? | give.q | hfad |
| what that car in gallery go | Does he go to the gallery by car? | go.yn | hfad |
| this folder strong | Is this folder strong? | is.thing_adj.yn | bare |
| yesterday mine [pronouns] sister temperature check | My sister checked the temperature yesterday. | act.past | bare |
| you examination [classroom] no continue | You do not continue the examination. | act.neg | bare |
| i (me) seven oclock lunch eat | I have lunch at seven o'clock. | num.at_oclock | bare |
| tomorrow you grandmother (paternal) barber shop go | Your grandmother will go to the barber shop tomorrow. | go.fut | bare |
| noon [calendar-time] you computer game download | You download the computer game at noon. | act.habit | bare |
| brother in law (sala) very intelligent | The brother-in-law is very intelligent. | short.person_very_adj | hfad |
| what woman cat draw | Does the woman draw a cat? | act.yn | hfad |
| night you papa university in addition learn | Your father learns addition at the university at night. | act.habit | hfad |
| tomorrow you institute from no come | You will not come from the institute tomorrow. | come.fut_neg | bare |
| i (me) motorcycle in cafe go want | I want to go to the cafe by motorcycle. | go.want | bare |
| what that that mother with cafeteria go | Does he go to the cafeteria with his mother? | go.yn | hfad |
| we garden in tennis no play | We do not play tennis in the garden. | act.neg | bare |

## 10. 30 random sentences of the HFAD-only file (seed 20261201)

| HFAD glosses | English | pattern |
|---|---|---|
| aap to identity-card of(ki) necessary is | You need an identity card. | dat.need |
| principal famous | The principal is famous. | short.noun_adj_no_is |
| tm ny lahore in liberty(place) not dikha | You did not see Liberty Market in Lahore. | see.all |
| murree ka weather good is | The weather in Murree is good. | cop.weather |
| mera brother anger does(krta) is | My brother gets angry. | do.simple |
| monitor(prefect) city gia | The class monitor went to the city. | short.three |
| tmhara papa bank(institution) kesy gia | How did your father go to the bank? | go.how |
| monitor(prefect) office gia | The class monitor went to the office. | short.three |
| sharpener find | Look for the sharpener. | short.command2 |
| me meter-rod give | Give me a ruler. | short.three |
| hmary city in 1 new hotel make ga(will) | A new hotel will be built in our city. | stem.being_built |
| aap tomorrow apni mother of(ky) with murree jaein | Go to Murree with your mother tomorrow. | go.command |
| tm hmary papa of(ki) complaint kro | Complain about our father. | do.object |
| what meri mmani gate(noun) at wait does(krti) is | Does my aunt wait at the door? | do.simple |
| indeed that jungle in are | They are in the forest for sure. | mod.perhaps |
| ab aap ka brother story start kry ga(will) | Your brother will start the story now. | do.object |
| morning aap car in not aaey | You did not come by car in the morning. | come.past |
| aap ka relative(family) and mother gujarat in are | Your relative and mother are in Gujrat. | kin.and |
| 7 old-man | Seven old men. | short.phrase2 |
| patient(sick) lazy | The patient is lazy. | short.noun_adj_no_is |
| aap ka husband and khalu conversation krty(do) are | Your husband and uncle talk. | kin.and |
| hmara juice spoiled is | Our juice is bad. | cop.thing_adj |
| what hmari mother to blue color admire is | Does our mother like the colour blue? | dat.like |
| tmhara brother very weak is | Your brother is very weak. | cop.person_adj |
| that servant market in tha | That servant was at the market. | cop.person_in_place |
| tm tomorrow mery house aao | Come to my house tomorrow. | come.command |
| tmhara brother peshawar jaey ga(will) | Your brother will go to Peshawar. | go.future |
| what it u(double-handed-letter) is | Is this the letter U (two-handed sign)? | letters.this_is |
| i(me) minar-e-pakistan in thi | I was at Minar-e-Pakistan. | cop.person_in_place |
| ab apny doctor(physician) of(ky) with liberty(place) not jaein | Do not go to Liberty Market with your doctor now. | go.command |

## 11. Keyword file for the 225 psl.org.pk sentences

`data/manifests/fesf_sentence_keywords.csv` (an automatic guess, not a transcription; see `results/psl_sent/fesf_sentence_keywords_README.md`): sentences = 225; with_at_least_2_content_lemmas = 165; with_at_least_2_content_lemmas_all_with_an_hfad_sign = 30; content_lemmas_with_a_sign_total = 561; of_these_with_an_hfad_sign = 315; sentences_with_a_word_without_sign = 110; distinct_words_without_sign = 98; vocabulary_mode = word_table.

## 12. Recording list

`results/psl_sent/recording_list_v0.md` and `.csv`: 209 missing words, 4860 one-signer lemmas. Top 15 missing: last night (430569), classmate (294654), can (171470), students (170888), driver (151873), have (130189), person (116864), boys (108657), girls (108608), lesson (53167), food (51718), table (50983), listen (48642), small (44499), clean (38504). Top 15 one-signer: like (107855), yesterday (105536), want (55944), but (53545), father (50250), this (32198), why (28087), read (25410), need (25298), buy (23751), bring (21757), because (21428), learn (20953), eat (18310), than (18186).

## 13. What could NOT be verified, and what was removed

- Whether any of the word orders above is right for PSL. A fluent signer has to review them.
- Whether the three Urdu forms of one HFAD word (tha / thi / thy, ka / ki / ky, mera / meri / mery, jaun / jao / jaein ...) are visibly different signs. The writer picks the form Urdu grammar asks for; if the videos show the same sign, the choice does not matter.
- The Urdu noun genders used for agreement (writer's own knowledge, no native check).
- The meaning of each sign beyond its label: no video was watched in this work. The writer read labels and word lists only.
- The English of rare words (articles, plurals) was not proof-read line by line.
- The keyword file for the 225 real sentences is an automatic guess; nobody compared it with the videos.
- The capacity numbers are estimates (mean product of the numbers of options along random paths with uniform choices); they count different paths, a few of which give the same sentence, and they are dominated by the widest patterns.
- Letter signs used as words were REMOVED after the coordinator's review. `pk-dictionary-mapping.json` files these English words under letter signs: m(double-handed-letter) = monday, t(double) = tuesday, w(double) = wednesday, s(double) = september, n(double) = november, o(single) = october, k(double) = karachi, p(double) = pakistan / pakistani, q(double) = quetta / question, a(double) = answer, v(single) = 2 / two, w(single) = 3 / three. The first draft of the HFAD-only file used them as those words (days, months, Karachi, Quetta, Pakistan, 2, 3). They are now used only as letters (pattern letters.this_is); numbers come only from the HFAD number signs 1, 4-10, 100, 500, 1000, 10000, 100000, 10000000. The team may want to look at those videos: if the word list is right, HFAD does hold signs for Monday, Pakistan, 2 and 3.
- Other places where a sign carries a meaning wider than its label, kept because the HFAD English / Urdu word list of the gloss supports it: make (Urdu ban: become, be built, build), admire (pasand: like), necessary (zaroorat: need), interesting (shoq: fond of), find (dhund: look for), beg (mang: ask for), spoiled (kharab: broken, bad), duty (naukri: job), desk (mez: table), gate(noun) (darwaza: door), slippers (joota: shoe), accounting (hisab / riazi: maths), approval (ijazat: permission), trouble (masla: problem), cold (sardi: cold weather), heat(noun) (garmi: hot weather), all + day (har din: every day), ground(land) (maidan: field), what (kya: also the yes / no question particle), to (ko: also after day names, sunday to = on Sunday), hurry (jaldi: early, quickly). `not` is used only as negation although its word list also has "leaf" and "green".
- The word table marks 20 one-word entries of the dictionary's `sentences` category as words (where, why, which, whose, yes, please, hello, goodbye, maybe, congratulations, eid, beware, wow, and the ones matched to HFAD: what, who, when, how, no, welcome). The first brief said all 225 `sentences` rows are test material. The full file follows the word table (switch --no-single-word-test-entries turns them off). All 225 rows stay in the ban list, and no written sentence has fewer than 2 signs, so none of the 225 can be reproduced; but the single clips of these words would be used for stitching. This needs a decision by the team.
- That the stored files are reproduced bit for bit by a second run with the same seed: not re-run (the one-million run takes about 90 minutes). Determinism is tested on the first 1,500 sentences of the stream in tests/test_psl_sent_sentences.py. After the files were written, one line was added to each iter_sentences() that only acts when length_shares=None (keeps 2 to 8 / 2 to 9 signs); the default path that made the files is unchanged.
- The counts in the recording list depend on the weights the writer gave to wished words inside the templates (for example "last night" is offered in every past-tense sentence, so it comes out on top). They rank roughly; they are not a measure of how common a word is in real signing.

## 14. Vocabulary notes of this run

- own vocabulary: 6243 keys; HFAD word signs 705 (strong match 410, hand alias 61, own key 234, of these 0 spelled like an unmatched dictionary word and kept apart as 'word@hfad')
- word table psl_word_table.csv: 7304 rows; 6243 of 6243 internal keys linked to a table lemma, 0 kept their own lemma and signer count
- one-word `sentences` entries used as words (word table says kind = word): 13: beware, congratulations, eid, goodbye, hello, maybe, please, where, which, whose, why, wow, yes
