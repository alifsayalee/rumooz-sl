# PSL sentence data: word table, clip index, cut points

Made by `scripts/psl_sent/make_data_report.py` from `data/manifests/psl_word_table.csv` and `data/manifests/psl_clip_index.csv`. Every number below was counted by that script from the two CSVs (nothing is typed in by hand except the columns "looks right?" and "what the plot shows" in section 6, which come from `results/psl_sent/segment_plot_verdicts.csv`: Claude wrote that file after opening each PNG; a verdict is shown only while the cut it was written for is unchanged).

## 1. Word table: row counts

- rows: **7304** = 6516 psl.org.pk dictionary entries + 788 HFAD entries; distinct sign_id: 7304
- distinct lemmas: **6612** (rows without a lemma = sentences: 218)

### by source and kind

| source | kind | rows |
|---|---|---|
| hfad | letter | 68 |
| hfad | name-or-brand | 8 |
| hfad | number | 15 |
| hfad | sentence | 13 |
| hfad | word | 684 |
| psl_dictionary | letter | 66 |
| psl_dictionary | name-or-brand | 172 |
| psl_dictionary | number | 51 |
| psl_dictionary | sentence | 205 |
| psl_dictionary | word | 6022 |

### by source, pos and where the pos comes from

| source | pos | pos_source | rows |
|---|---|---|---|
| hfad | adjective | category | 25 |
| hfad | adjective | guess | 3 |
| hfad | adverb | category | 2 |
| hfad | adverb | guess | 5 |
| hfad | noun | category | 19 |
| hfad | noun | guess | 520 |
| hfad | noun | label | 3 |
| hfad | number | category | 13 |
| hfad | number | label | 2 |
| hfad | other | category | 53 |
| hfad | other | guess | 2 |
| hfad | other | label | 15 |
| hfad | other | not_applicable | 13 |
| hfad | preposition | category | 6 |
| hfad | preposition | guess | 7 |
| hfad | pronoun | category | 13 |
| hfad | pronoun | guess | 10 |
| hfad | question | guess | 1 |
| hfad | question | label | 6 |
| hfad | verb | category | 42 |
| hfad | verb | guess | 23 |
| hfad | verb | label | 5 |
| psl_dictionary | adjective | category | 428 |
| psl_dictionary | adverb | category | 67 |
| psl_dictionary | adverb | guess | 8 |
| psl_dictionary | noun | category | 452 |
| psl_dictionary | noun | guess | 4698 |
| psl_dictionary | number | category | 51 |
| psl_dictionary | other | category | 66 |
| psl_dictionary | other | guess | 11 |
| psl_dictionary | other | not_applicable | 205 |
| psl_dictionary | preposition | category | 24 |
| psl_dictionary | pronoun | category | 22 |
| psl_dictionary | question | guess | 2 |
| psl_dictionary | question | label | 8 |
| psl_dictionary | verb | category | 471 |
| psl_dictionary | verb | label | 3 |

### by pos (all rows)

| pos | rows |
|---|---|
| adjective | 456 |
| adverb | 82 |
| noun | 5692 |
| number | 66 |
| other | 365 |
| preposition | 37 |
| pronoun | 45 |
| question | 17 |
| verb | 544 |

### lemmas by number of signers

| signers | lemmas (n_signers_total: by definition) | lemmas (n_signers_with_points: point file exists now) |
|---|---|---|
| 0 | 0 | 5882 |
| 1 | 5882 | 0 |
| 2 | 0 | 0 |
| 3 | 301 | 630 |
| 4 | 393 | 64 |
| 5 | 36 | 36 |

n_signers_total counts the dictionary signer for all 6,516 dictionary entries, but only 100 dictionary words have a point file now. Lemmas with 3 or more signers by kind: letter 44, name-or-brand 8, number 15, word 663.

Signer sets (n_signers_total):

| signers | rows |
|---|---|
| hfad_m1;person205;person255 | 301 |
| psl_dict | 5882 |
| psl_dict;hfad_m1;person205;person255 | 393 |
| psl_dict;hfad_m1;person205;person255;hassan | 36 |

## 2. Special cases and what was done

- **Multi-word labels**: 1884 dictionary rows that are not sentences have 2 or more words (`n_words` > 1, flag `multiword`). Kept as ONE row and ONE lemma each ("absent minded"); nothing is split. HFAD rows with `n_words` > 1 and kind not sentence: 59.
- **Brackets**: 203 dictionary rows. The bracket text goes to `sense`, the rest to `lemma_base`. The lemma is the plain base when no other dictionary word has it, else "base (sense)".
- **Slashes**: 11 dictionary rows with "/" outside brackets ("actor/actress"). Kept as one row, lemma "actor / actress"; not split into two words.
- **Duplicate labels**: psl_full_index.csv has 6476 distinct norm_label values; 38 of them are used by more than one row (78 rows). After taking the bracket part out, 94 bases are shared by 197 rows. None is merged and none is dropped: 82 rows got "base (sense)", 39 kept the plain base (the only row of its group without a sense), 68 got "base [category]", 8 got " #word_id" as well (same label twice in the same category).
- **Sentences category** (225 rows): 205 rows with 2 or more words are kind = sentence (no lemma, test_only = 1); 20 one-word rows are kind = word: Congratulations!, goodbye, how?, please, welcome, what?, who?, whose?, yes, Eid, how, beware, hello, maybe, when?, where?, which?, why?, Wow!, No.
- **HFAD sentences**: 13 HFAD entries are listed in pk-sentence-mapping.json and are kind = sentence (no lemma, test_only = 1); 10 of them have `components`: `hfad:aap-ka-nam-kya(what)-hy` = aap ka name what is; `hfad:allah-hm(us)-pr-rehm-amen` (no components); `hfad:apna(zati)-kam-kro` = apna(zati) work kro; `hfad:hm(we)-aaein` = we aaein; `hfad:hm(we)-jaein-gy` = we jaein gy; `hfad:hmari-zban-ki-grh-khol` (no components); `hfad:hmary-ilm-mein(in)-azafh-amen` (no components); `hfad:main(i)-aaun` = i(me) aaun; `hfad:tm-aao` = tm aao; `hfad:wo-aaei(came)` = that aaei(came); `hfad:wo-aaey` = that aaey; `hfad:wo-aaia(came)` = that aaia(came); `hfad:wo-gia-tha` = that gia tha.
- **Strong matches**: 447 dictionary rows have a strong HFAD label; they name 475 different HFAD-1 glosses (a cell can hold several labels joined by ";"). Labels outside the 788 HFAD-1 videos: ['pk-hfad-2_hour'] (kept in `strong_match` of the dictionary row, flag `strong_label_not_in_hfad1`, no HFAD row exists for it).
- **How the HFAD rows got their lemma** (`lemma_rule`):

| lemma_rule | rows |
|---|---|
| none | 13 |
| number_join | 9 |
| own_ambiguous | 7 |
| own_no_match | 291 |
| own_rejected | 3 |
| strong_auto | 10 |
| strong_manual | 15 |
| strong_single | 440 |

- **Weak synonyms**: 199 dictionary rows carry `weak_synonym_of`; no lemma was merged because of it.
- **Hassan**: {'strong': 36, 'weak': 5} pairs in configs/hassan_test_pairs.csv; only strong pairs add the signer `hassan` to a lemma (weak ones are flagged `hassan_weak_pair_not_counted`).
- All flags:

| flag | rows |
|---|---|
| bracket | 203 |
| candidate_rejected_kind_mismatch | 6 |
| compound | 35 |
| dup_label | 197 |
| hassan_weak_pair_not_counted | 5 |
| joined_by_text_not_by_match_table | 9 |
| multiword | 1884 |
| place_name | 142 |
| same_base_as_dictionary_word | 4 |
| sentences_category_single_word | 20 |
| slash | 11 |
| strong_label_not_in_hfad1 | 1 |

### HFAD glosses named by more than one dictionary word in the strong column

`strong_auto` = chosen by the score, `strong_manual` = chosen by hand from the labels (table MANUAL_CHOICE in build_word_table.py), `strong_single` = only one candidate left after the letter / non-letter check, `own_ambiguous` = no choice possible, the HFAD sign keeps its own lemma.

| HFAD gloss | candidates | rule | taken | lemma |
|---|---|---|---|---|
| c(double-handed-letter) | psl:6127 C++ [computer]; psl:6881 C# [computer]; psl:136 C [english-alphabet] | strong_single | psl:136 | c |
| c(single-handed-letter) | psl:6127 C++ [computer]; psl:6881 C# [computer]; psl:136 C [english-alphabet] | strong_single | psl:136 | c |
| chcha | psl:1739 uncle (chacha) [family-marriage]; psl:1740 uncle (maamoo) [family-marriage] | strong_manual | psl:1739 | uncle (chacha) |
| chchi | psl:1596 aunt (khala) [family-marriage]; psl:1597 aunt (phuppi) [family-marriage] | own_ambiguous |  | chchi |
| duty | psl:3349 duty [nouns-general]; psl:3757 job [office] | strong_auto | psl:3349 | duty |
| examination | psl:1288 examination [classroom]; psl:2343 examination [health-medical-care] | strong_manual | psl:1288 | examination [classroom] |
| final | psl:5702 last [adjectives]; psl:3406 final [nouns-general] | strong_auto | psl:3406 | final |
| focus | psl:4919 concentrate [verbs]; psl:5046 focus [verbs] | strong_auto | psl:5046 | focus |
| foundation | psl:657 foundation [beauty]; psl:7435 foundation (makeup) [beauty] | own_ambiguous |  | foundation [hfad] |
| free(at-liberty) | psl:5618 free [adjectives]; psl:5052 free [verbs] | own_ambiguous |  | free (at liberty) |
| gujranwala | psl:3802 Gujranwala [pakistan-places]; psl:7463 Gujranwala (Punjab) [pakistan-places] | strong_manual | psl:3802 | gujranwala |
| kesa | psl:4324 how? [sentences]; psl:7493 how [sentences] | strong_manual | psl:4324 | how [sentences] #4324 |
| kesi | psl:4324 how? [sentences]; psl:7493 how [sentences] | strong_manual | psl:4324 | how [sentences] #4324 |
| kesy | psl:4324 how? [sentences]; psl:7493 how [sentences] | strong_manual | psl:4324 | how [sentences] #4324 |
| khalh | psl:1596 aunt (khala) [family-marriage]; psl:1597 aunt (phuppi) [family-marriage] | strong_manual | psl:1596 | aunt (khala) |
| khalu | psl:1739 uncle (chacha) [family-marriage]; psl:1740 uncle (maamoo) [family-marriage] | own_ambiguous |  | khalu |
| male | psl:5723 male [adjectives]; psl:1684 man [family-marriage] | strong_auto | psl:5723 | male |
| mamon | psl:1739 uncle (chacha) [family-marriage]; psl:1740 uncle (maamoo) [family-marriage] | strong_manual | psl:1740 | uncle (maamoo) |
| march(month) | psl:1169 March [calendar-time]; psl:5126 march [verbs] | strong_manual | psl:1169 | march [calendar-time] |
| mera | psl:3114 mine [military]; psl:4106 mine [pronouns] | strong_manual | psl:4106 | mine [pronouns] |
| meri | psl:3114 mine [military]; psl:4106 mine [pronouns] | strong_manual | psl:4106 | mine [pronouns] |
| mery | psl:3114 mine [military]; psl:4106 mine [pronouns] | strong_manual | psl:4106 | mine [pronouns] |
| mmani | psl:1596 aunt (khala) [family-marriage]; psl:1597 aunt (phuppi) [family-marriage] | own_ambiguous |  | mmani |
| noon | psl:394 Noon [alphabet-urdu]; psl:8044 Noon [calendar-time] | strong_single | psl:8044 | noon [calendar-time] |
| orange(color) | psl:1445 orange [colors]; psl:2035 orange [fruits] | strong_auto | psl:1445 | orange [colors] |
| orange(fruit) | psl:1445 orange [colors]; psl:2035 orange [fruits] | strong_auto | psl:2035 | orange [fruits] |
| paternal-grandfather | psl:1653 grandfather (maternal) [family-marriage]; psl:1654 grandfather (paternal) [family-marriage] | strong_auto | psl:1654 | grandfather (paternal) |
| paternal-grandmother | psl:1655 grandmother (maternal) [family-marriage]; psl:1656 grandmother (paternal) [family-marriage] | strong_auto | psl:1656 | grandmother (paternal) |
| patient(sick) | psl:5781 patient [adjectives]; psl:6017 patient (hospital) [vocational] | strong_manual | psl:6017 | patient (hospital) |
| phupha | psl:1739 uncle (chacha) [family-marriage]; psl:1740 uncle (maamoo) [family-marriage] | own_ambiguous |  | phupha |
| phuphi | psl:1596 aunt (khala) [family-marriage]; psl:1597 aunt (phuppi) [family-marriage] | strong_manual | psl:1597 | aunt (phuppi) |
| proud | psl:5805 proud [adjectives]; psl:3562 pride [nouns-general] | strong_auto | psl:5805 | proud |
| right(entitlement) | psl:5834 right (side) [adjectives]; psl:5833 right (correct) [adjectives]; psl:4710 right [transport] | own_ambiguous |  | right (entitlement) |
| turkey(country) | psl:771 turkey [birds]; psl:1550 Turkey [countries-continents] | strong_auto | psl:1550 | turkey [countries-continents] |
| who | psl:2498 WHO [health-medical-care]; psl:4391 who? [sentences] | strong_manual | psl:4391 | who [sentences] |

### Lemmas that hold more than one HFAD sign

33 lemmas (the match table gives several HFAD glosses to one dictionary word, for example the two hand forms of a letter or the Urdu forms of one verb). These are different videos, possibly different signs, under one lemma: a = hfad:a(double-handed-letter), hfad:a(single-handed-letter); b = hfad:b(double-handed-letter), hfad:b(single-handed-letter); c = hfad:c(double-handed-letter), hfad:c(single-handed-letter); come = hfad:aaein, hfad:aao, hfad:aaun; d = hfad:d(double-handed-letter), hfad:d(single-handed-letter); do = hfad:krein, hfad:kro, hfad:krty(do), hfad:krun, hfad:kry; e = hfad:e(double-handed-letter), hfad:e(single-handed-letter); f = hfad:f(double-handed-letter), hfad:f(single-handed-letter); g = hfad:g(double-handed-letter), hfad:g(single-handed-letter); go = hfad:jaein, hfad:jaey, hfad:jao, hfad:jaun; h = hfad:h(double-handed-letter), hfad:h(single-handed-letter); how [sentences] #4324 = hfad:kesa, hfad:kesi, hfad:kesy; i = hfad:i(double-handed-letter), hfad:i(single-handed-letter); j = hfad:j(double-handed-letter), hfad:j(single-handed-letter); k = hfad:k(double-handed-letter), hfad:k(single-handed-letter); m = hfad:m(double-handed-letter), hfad:m(single-handed-letter); mine [pronouns] = hfad:mera, hfad:meri, hfad:mery; n = hfad:n(double-handed-letter), hfad:n(single-handed-letter); our = hfad:hmara, hfad:hmari, hfad:hmary; p = hfad:p(double-handed-letter), hfad:p(single-handed-letter); q = hfad:q(double-handed-letter), hfad:q(single-handed-letter); r = hfad:r(double-handed-letter), hfad:r(single-handed-letter); s = hfad:s(double-handed-letter), hfad:s(single-handed-letter); see = hfad:dekhein, hfad:dekho, hfad:dekhun, hfad:dekhy; spring = hfad:spring(season), hfad:spring(water-basin); t = hfad:t(double-handed-letter), hfad:t(single-handed-letter); u = hfad:u(double-handed-letter), hfad:u(single-handed-letter); v = hfad:v(double-handed-letter), hfad:v(single-handed-letter); w = hfad:w(double-handed-letter), hfad:w(single-handed-letter); x = hfad:x(double-handed-letter), hfad:x(single-handed-letter); y = hfad:y(double-handed-letter), hfad:y(single-handed-letter); you = hfad:aap, hfad:tm, hfad:tmhein; z = hfad:z(double-handed-letter), hfad:z(single-handed-letter).

## 3. Word table: 30 random rows

| sign_id | lemma | sense | english | urdu | category_slug | kind | pos | pos_source | n_signers_total | signers_with_points | lemma_rule | weak_synonym_of | flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| psl:928 | rotary club |  | Rotary Club |  | brand-names | name-or-brand | noun | guess | 1 |  | unique |  | multiword |
| psl:1597 | aunt (phuppi) | phuppi | aunt (phuppi) | پھوپھی \| پھوپھو | family-marriage | word | noun | guess | 4 | hfad_m1;person205;person255 | dup_sense |  | bracket;dup_label |
| psl:967 | book store |  | book store |  | buildings-places | word | noun | guess | 1 |  | unique |  | multiword |
| psl:1467 | flash drive |  | flash drive |  | computer | word | noun | guess | 1 |  | unique |  | multiword |
| psl:1340 | neat |  | neat |  | cleaning-products | word | noun | guess | 1 |  | unique |  |  |
| psl:1090 | floor cleaner |  | Floor Cleaner |  | burger-king | word | noun | guess | 1 |  | unique |  | multiword |
| psl:395 | noon ghunna |  | Noon Ghunna |  | alphabet-urdu | letter | other | category | 1 |  | unique |  | multiword |
| hfad:zoein | zoein |  | ظ | ظ | hfad | letter | other | label | 3 | hfad_m1;person205;person255 | own_no_match |  |  |
| psl:505 | pottery |  | Pottery |  | arts | word | noun | guess | 1 |  | unique |  |  |
| psl:6846 | vector graphics |  | Vector graphics |  | computer | word | noun | guess | 1 |  | unique |  | multiword |
| psl:911 | mitsubishi |  | Mitsubishi |  | brand-names | name-or-brand | noun | guess | 1 |  | unique |  |  |
| psl:2232 | future tense |  | future tense |  | grammar | word | noun | guess | 1 |  | unique |  | multiword |
| hfad:weak | weak |  | weak \| weaker \| weakness | کمزور \| کمزوری | hfad | word | adjective | category | 4 | hfad_m1;person205;person255 | strong_single |  |  |
| psl:5990 | wrong |  | wrong | غَلَط | adjectives | word | adjective | category | 4 | psl_dict;hfad_m1;person205;person255 | unique |  |  |
| hfad:flour | flour |  | flour | آٹا \| آٹے | hfad | word | noun | guess | 3 | hfad_m1;person205;person255 | own_no_match |  |  |
| psl:3269 | checklist |  | checklist |  | nouns-general | word | noun | category | 1 |  | unique |  |  |
| hfad:iron(metal) | iron | metal | iron(metal) | لوہا \| لوہے \| فولاد | hfad | word | noun | guess | 4 | hfad_m1;person205;person255 | strong_single |  |  |
| psl:1166 | july |  | July | جولائی | calendar-time | word | noun | guess | 4 | hfad_m1;person205;person255 | unique |  |  |
| psl:4656 | chair lift |  | chair lift |  | transport | word | noun | guess | 1 |  | unique |  | multiword |
| psl:5038 | fascinate |  | fascinate |  | verbs | word | verb | category | 1 |  | unique |  |  |
| psl:588 | fill |  | Fill |  | banking | word | noun | guess | 1 |  | dup_plain |  | dup_label |
| psl:2118 | mountain peak |  | mountain peak |  | geography | word | noun | guess | 1 |  | unique |  | multiword |
| psl:7993 | self desire |  | self desire |  | islamic-signs | word | noun | guess | 1 |  | unique |  | multiword |
| psl:1061 | bbq sauce |  | BBQ Sauce |  | burger-king | word | noun | guess | 1 |  | unique |  | multiword |
| hfad:phupha | phupha |  | uncle(father's-sister's-husband-پھوپھا) | پھوپھا | hfad | word | noun | guess | 3 | hfad_m1;person205;person255 | own_ambiguous |  |  |
| psl:4038 | potter |  | potter |  | professions | word | noun | guess | 1 |  | unique |  |  |
| psl:4481 | cinnamon |  | cinnamon |  | spices | word | noun | guess | 1 |  | unique |  |  |
| psl:4193 | invertebrate |  | invertebrate |  | science | word | noun | guess | 1 |  | unique |  |  |
| psl:4876 | bump |  | bump |  | verbs | word | verb | category | 1 |  | unique |  |  |
| psl:2324 | diarrhea |  | diarrhea |  | health-medical-care | word | noun | guess | 1 |  | unique |  |  |

### 15 more random rows from HFAD (the table above is mostly dictionary rows)

| sign_id | lemma | sense | english | urdu | category_slug | kind | pos | pos_source | n_signers_total | signers_with_points | lemma_rule | weak_synonym_of | flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hfad:scarf | scarf |  | scarf \| dupatta | دوپٹہ \| اسکارف \| سکارف | hfad | word | noun | guess | 3 | hfad_m1;person205;person255 | own_no_match |  |  |
| hfad:quick | quick |  | quick \| fast(quick) \| quickly \| rapid(quick) \| speedy \| rapidly \| swiftly | تیز \| تیزی | hfad | word | adjective | guess | 3 | hfad_m1;person205;person255 | own_no_match |  |  |
| hfad:very | very |  | very \| many \| a lot \| lots | بہت \| نہایت \| انتہائی \| شدید | hfad | word | noun | guess | 3 | hfad_m1;person205;person255 | own_no_match |  |  |
| hfad:fighter-jet | fighter jet |  | fighter jet \| fighter plane(airplane) \| military aircraft | جنگی جہاز \| جنگی طیارہ \| جنگی طیارے \| فائٹر جیٹ \| فوجی طیارہ \| فوجی طیارے | hfad | word | noun | guess | 3 | hfad_m1;person205;person255 | own_no_match |  |  |
| hfad:k(single-handed-letter) | k | single handed letter | k(single-handed-letter) \| ک | کے(k-single-handed-letter) \| ک | hfad | letter | other | category | 4 | hfad_m1;person205;person255 | strong_single |  |  |
| hfad:murree | murree |  | murree | مری(جگہ) | hfad | word | noun | guess | 3 | hfad_m1;person205;person255 | own_no_match |  |  |
| hfad:ship(boat) | ship | boat | ship(boat) | بحری جہاز \| سمندری جہاز | hfad | word | noun | guess | 4 | hfad_m1;person205;person255 | strong_single |  |  |
| hfad:rickshaw | rickshaw |  | rickshaw \| chingchi | رکشہ \| رکشا \| رکشے \| چنگ چی \| چنگچی | hfad | word | noun | guess | 4 | hfad_m1;person205;person255 | strong_single |  |  |
| hfad:rumor | rumor |  | rumor \| rumour | افواہ | hfad | word | noun | guess | 3 | hfad_m1;person205;person255 | own_no_match |  |  |
| hfad:brothers-son | brothers son |  | brother's son \| nephew(brother's-son) | بھتیجا \| بھتیجے | hfad | word | noun | guess | 3 | hfad_m1;person205;person255 | own_no_match |  | compound |
| hfad:peacock | peacock |  | peacock | مور \| مورنی | hfad | word | noun | guess | 4 | psl_dict;hfad_m1;person205;person255 | strong_single |  |  |
| hfad:ink | ink |  | ink | سیاہی(قلم) \| روشنائی | hfad | word | noun | guess | 4 | hfad_m1;person205;person255 | strong_single |  |  |
| hfad:q(double-handed-letter) | q | double handed letter | q(double-handed-letter) \| quetta \| question | کیو(q-double-handed-letter) \| کوئٹہ \| سوال | hfad | letter | other | category | 4 | hfad_m1;person205;person255 | strong_single |  |  |
| hfad:may(month) | may | month | may(month) | مئی | hfad | word | noun | guess | 4 | hfad_m1;person205;person255 | strong_single |  | compound |
| hfad:act-upon | act upon |  | act upon \| process | عمل \| کارروائی \| طریقہ کار | hfad | word | noun | guess | 3 | hfad_m1;person205;person255 | own_no_match |  |  |

## 4. Clip index: counts

- rows: **2505** point files found now.

| signer_id | source_folder | rows |
|---|---|---|
| hassan | data/landmarks/tasks/hassan | 41 |
| hfad_m1 | data/landmarks/tasks_full/hfad_full | 788 |
| person205 | data/landmarks/hfad_rep_fixed/person205_front | 788 |
| person255 | data/landmarks/hfad_rep_fixed/person255_front | 788 |
| psl_dict | data/landmarks/tasks/psl_dictionary/1-adjectives | 8 |
| psl_dict | data/landmarks/tasks/psl_dictionary/10-around-the-house | 2 |
| psl_dict | data/landmarks/tasks/psl_dictionary/11-arts | 1 |
| psl_dict | data/landmarks/tasks/psl_dictionary/12-banking | 1 |
| psl_dict | data/landmarks/tasks/psl_dictionary/17-birds | 2 |
| psl_dict | data/landmarks/tasks/psl_dictionary/2-adverbs | 1 |
| psl_dict | data/landmarks/tasks/psl_dictionary/20-buildings-places | 2 |
| psl_dict | data/landmarks/tasks/psl_dictionary/22-calendar-time | 11 |
| psl_dict | data/landmarks/tasks/psl_dictionary/24-classroom | 12 |
| psl_dict | data/landmarks/tasks/psl_dictionary/27-colors | 8 |
| psl_dict | data/landmarks/tasks/psl_dictionary/3-airport | 1 |
| psl_dict | data/landmarks/tasks/psl_dictionary/32-family-marriage | 10 |
| psl_dict | data/landmarks/tasks/psl_dictionary/41-grammar | 1 |
| psl_dict | data/landmarks/tasks/psl_dictionary/51-mammals | 3 |
| psl_dict | data/landmarks/tasks/psl_dictionary/53-mathematics | 1 |
| psl_dict | data/landmarks/tasks/psl_dictionary/57-nouns-general | 1 |
| psl_dict | data/landmarks/tasks/psl_dictionary/58-numbers | 9 |
| psl_dict | data/landmarks/tasks/psl_dictionary/60-pakistan-places | 1 |
| psl_dict | data/landmarks/tasks/psl_dictionary/62-professions | 4 |
| psl_dict | data/landmarks/tasks/psl_dictionary/63-pronouns | 5 |
| psl_dict | data/landmarks/tasks/psl_dictionary/65-sentences | 5 |
| psl_dict | data/landmarks/tasks/psl_dictionary/72-verbs | 11 |

### cut points

| signer_id | segment_source | segment_ok | reason | note | rows |
|---|---|---|---|---|---|
| hassan | hassan_test_pairs | 1 | - | - | 41 |
| hfad_m1 | rule | 1 | - | - | 746 |
| hfad_m1 | rule | 1 | - | joined_2_runs | 1 |
| hfad_m1 | rule | 1 | - | no_hand_stretch | 18 |
| hfad_m1 | rule | 1 | - | no_hand_stretch;ends_up | 5 |
| hfad_m1 | rule | 1 | - | no_hand_stretch;starts_up | 15 |
| hfad_m1 | rule | 1 | - | starts_up | 3 |
| person205 | rule | 1 | - | - | 788 |
| person255 | rule | 1 | - | - | 784 |
| person255 | rule | 1 | - | ends_up | 1 |
| person255 | rule | 1 | - | joined_2_runs | 1 |
| person255 | rule | 1 | - | starts_up | 1 |
| person255 | rule | 1 | - | starts_up;ends_up | 1 |
| psl_dict | rule | 1 | - | repetition_1_of_2 | 61 |
| psl_dict | rule | 1 | - | repetition_2_of_2 | 39 |

| signer_id | clips | median frames | median kept frames | median kept share | min kept share | max kept share | stitch_ok | is_real_sentence | is_test_only |
|---|---|---|---|---|---|---|---|---|---|
| hassan | 41 | 294 | 93 | 0.34 | 0.09 | 0.42 | 0 | 0 | 41 |
| hfad_m1 | 788 | 51 | 47 | 0.93 | 0.78 | 1.00 | 775 | 13 | 13 |
| person205 | 788 | 71 | 53 | 0.75 | 0.59 | 0.89 | 775 | 13 | 13 |
| person255 | 788 | 85 | 64 | 0.76 | 0.50 | 1.00 | 775 | 13 | 13 |
| psl_dict | 100 | 243 | 74 | 0.30 | 0.12 | 0.42 | 100 | 0 | 0 |

### Number checks of the cut rule

- Same sign, two signers (person205 vs person255, 788 signs): length of the kept part in seconds, median 1.77 s vs 2.14 s, correlation 0.90 (the two cuts are made independently; a positive correlation means long signs are long for both).
- Same sign, two signers (hfad_m1 vs person205, 788 signs): length of the kept part in seconds, median 1.88 s vs 1.77 s, correlation 0.87 (the two cuts are made independently; a positive correlation means long signs are long for both).
- Same sign, two signers (hfad_m1 vs person255, 788 signs): length of the kept part in seconds, median 1.88 s vs 2.14 s, correlation 0.89 (the two cuts are made independently; a positive correlation means long signs are long for both).
- hfad_m1 (hands are usually NOT found while they hang down): 100.0 % of the frames in which MediaPipe found a hand lie inside the raised stretches (padded); 99.9 % of the frames outside them have no hand. Hand detection only decides whether a raised stretch counts at all, it does not set the start or end, so this is a nearly independent check.
- psl_dict (hands are usually NOT found while they hang down): 97.1 % of the frames in which MediaPipe found a hand lie inside the raised stretches (padded); 97.7 % of the frames outside them have no hand. Hand detection only decides whether a raised stretch counts at all, it does not set the start or end, so this is a nearly independent check.
- Dictionary clips: 100 of 100 show exactly 2 raised stretches (the two repetitions); length of the 2nd / 1st: median 1.00, min 0.54, max 1.47.
- Hassan: 41 of 41 clips took their cut points from configs/hassan_test_pairs.csv (all inside the clip); the height rule was NOT used for them.

## 5. Clip index: 30 random rows

| clip_id | lemma | kind | n_frames | fps | width | height | lhand_share | rhand_share | pose_share | sign_start | sign_end | segment_ok | segment_note | runs | is_real_sentence | is_test_only | stitch_ok |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| person205/pk-hfad-1_gold | gold | word | 97 | 30.000 | 1080 | 1920 | 1.000 | 0.918 | 1.000 | 6 | 85 | 1 |  | 10-81 | 0 | 0 | 1 |
| person205/pk-hfad-1_neighbors | neighbors | word | 74 | 30.004 | 1080 | 1920 | 0.797 | 0.770 | 1.000 | 13 | 67 | 1 |  | 17-63 | 0 | 0 | 1 |
| hfad_m1/pk-hfad-1_washroom | washroom | word | 63 | 25.000 | 640 | 480 | 0.397 | 0.778 | 1.000 | 1 | 60 | 1 |  | 4-57 | 0 | 0 | 1 |
| person255/pk-hfad-1_college | college | word | 82 | 29.967 | 1080 | 1920 | 1.000 | 1.000 | 1.000 | 14 | 70 | 1 |  | 17-65 | 0 | 0 | 1 |
| hfad_m1/pk-hfad-1_chcha | uncle (chacha) | word | 71 | 25.000 | 640 | 480 | 0.000 | 0.620 | 1.000 | 1 | 67 | 1 |  | 4-64 | 0 | 0 | 1 |
| person255/pk-hfad-1_apostle | apostle | word | 101 | 29.967 | 1080 | 1920 | 1.000 | 1.000 | 1.000 | 11 | 93 | 1 |  | 15-91 | 0 | 0 | 1 |
| person205/pk-hfad-1_samosa | samosa | word | 63 | 29.995 | 1080 | 1920 | 0.857 | 0.825 | 1.000 | 8 | 50 | 1 |  | 12-46 | 0 | 0 | 1 |
| hfad_m1/pk-hfad-1_us(we) | us | word | 51 | 25.000 | 640 | 480 | 0.000 | 0.706 | 1.000 | 1 | 47 | 1 |  | 4-44 | 0 | 0 | 1 |
| person205/pk-hfad-1_monitor(prefect) | monitor | word | 59 | 30.005 | 1080 | 1920 | 1.000 | 0.542 | 1.000 | 9 | 52 | 1 |  | 13-48 | 0 | 0 | 1 |
| person255/pk-hfad-1_law | law | word | 76 | 29.964 | 1080 | 1920 | 1.000 | 1.000 | 1.000 | 15 | 70 | 1 |  | 20-68 | 0 | 0 | 1 |
| hfad_m1/pk-hfad-1_night | night | word | 47 | 25.000 | 640 | 480 | 0.340 | 0.681 | 1.000 | 1 | 45 | 1 |  | 4-41 | 0 | 0 | 1 |
| hfad_m1/pk-hfad-1_sisters-son | sisters son | word | 73 | 25.000 | 640 | 480 | 0.055 | 0.740 | 1.000 | 1 | 69 | 1 |  | 4-66 | 0 | 0 | 1 |
| person255/pk-hfad-1_newspaper | newspaper | word | 84 | 29.975 | 1080 | 1920 | 1.000 | 1.000 | 1.000 | 16 | 71 | 1 |  | 20-66 | 0 | 0 | 1 |
| person205/pk-hfad-1_wedding | wedding | word | 62 | 30.005 | 1080 | 1920 | 0.742 | 0.823 | 1.000 | 9 | 50 | 1 |  | 12-46 | 0 | 0 | 1 |
| person205/pk-hfad-1_pink | pink | word | 66 | 29.995 | 1080 | 1920 | 1.000 | 0.773 | 1.000 | 9 | 52 | 1 |  | 13-48 | 0 | 0 | 1 |
| person255/pk-hfad-1_anarkali | anarkali | word | 94 | 29.971 | 1080 | 1920 | 0.989 | 1.000 | 1.000 | 6 | 77 | 1 |  | 11-73 | 0 | 0 | 1 |
| hfad_m1/pk-hfad-1_w(double-handed-letter) | w | letter | 52 | 25.000 | 640 | 480 | 0.577 | 0.596 | 1.000 | 2 | 49 | 1 |  | 6-45 | 0 | 0 | 1 |
| person205/pk-hfad-1_assembly(congregation) | assembly | word | 76 | 30.000 | 1080 | 1920 | 0.882 | 0.868 | 1.000 | 4 | 60 | 1 |  | 8-55 | 0 | 0 | 1 |
| person255/pk-hfad-1_pakistan-studies | pakistan studies | word | 111 | 29.973 | 1080 | 1920 | 1.000 | 0.964 | 1.000 | 15 | 103 | 1 |  | 19-98 | 0 | 0 | 1 |
| hfad_m1/pk-hfad-1_tools | tools | word | 64 | 25.000 | 640 | 480 | 0.250 | 0.734 | 1.000 | 1 | 61 | 1 |  | 4-58 | 0 | 0 | 1 |
| person205/pk-hfad-1_habit | habit | word | 68 | 30.004 | 1080 | 1920 | 0.838 | 0.838 | 1.000 | 9 | 57 | 1 |  | 14-52 | 0 | 0 | 1 |
| person255/pk-hfad-1_at | at | word | 60 | 29.964 | 1080 | 1920 | 1.000 | 1.000 | 1.000 | 15 | 53 | 1 |  | 19-48 | 0 | 0 | 1 |
| person255/pk-hfad-1_bus-stop | bus stop | word | 93 | 29.967 | 1080 | 1920 | 1.000 | 1.000 | 1.000 | 17 | 84 | 1 |  | 21-80 | 0 | 0 | 1 |
| person205/pk-hfad-1_complaint | complaint | word | 57 | 29.995 | 1080 | 1920 | 1.000 | 0.579 | 1.000 | 5 | 47 | 1 |  | 8-43 | 0 | 0 | 1 |
| person255/pk-hfad-1_sports | sports | word | 75 | 29.972 | 1080 | 1920 | 1.000 | 1.000 | 1.000 | 9 | 68 | 1 |  | 13-63 | 0 | 0 | 1 |
| psl_dict/1160-evening | evening | word | 263 | 24.811 | 1280 | 720 | 0.000 | 0.490 | 0.985 | 37 | 127 | 1 | repetition_1_of_2 | 41-122;161-215 | 0 | 0 | 1 |
| hfad_m1/pk-hfad-1_patient(sick) | patient (hospital) | word | 55 | 25.000 | 640 | 480 | 0.473 | 0.655 | 1.000 | 1 | 52 | 1 |  | 3-48 | 0 | 0 | 1 |
| person255/pk-hfad-1_ship(boat) | ship | word | 87 | 29.965 | 1080 | 1920 | 0.966 | 0.977 | 1.000 | 12 | 76 | 1 |  | 16-72 | 0 | 0 | 1 |
| person205/pk-hfad-1_irrigation | irrigation | word | 108 | 29.997 | 1080 | 1920 | 0.852 | 0.787 | 1.000 | 5 | 96 | 1 |  | 9-92 | 0 | 0 | 1 |
| person255/pk-hfad-1_has(chuki) | has (chuki) | word | 89 | 29.973 | 1080 | 1920 | 1.000 | 0.989 | 1.000 | 11 | 77 | 1 |  | 15-72 | 0 | 0 | 1 |

### all real-sentence clips

| clip_id | n_frames | sign_start | sign_end | segment_note | components | is_test_only | stitch_ok |
|---|---|---|---|---|---|---|---|
| hfad_m1/pk-hfad-1_aap-ka-nam-kya(what)-hy | 121 | 1 | 118 |  | aap ka name what is | 1 | 0 |
| hfad_m1/pk-hfad-1_allah-hm(us)-pr-rehm-amen | 169 | 1 | 167 |  |  | 1 | 0 |
| hfad_m1/pk-hfad-1_apna(zati)-kam-kro | 90 | 3 | 86 |  | apna(zati) work kro | 1 | 0 |
| hfad_m1/pk-hfad-1_hm(we)-aaein | 80 | 1 | 76 |  | we aaein | 1 | 0 |
| hfad_m1/pk-hfad-1_hm(we)-jaein-gy | 166 | 3 | 163 |  | we jaein gy | 1 | 0 |
| hfad_m1/pk-hfad-1_hmari-zban-ki-grh-khol | 150 | 1 | 145 |  |  | 1 | 0 |
| hfad_m1/pk-hfad-1_hmary-ilm-mein(in)-azafh-amen | 158 | 2 | 154 |  |  | 1 | 0 |
| hfad_m1/pk-hfad-1_main(i)-aaun | 70 | 0 | 66 | no_hand_stretch;starts_up | i(me) aaun | 1 | 0 |
| hfad_m1/pk-hfad-1_tm-aao | 67 | 1 | 63 |  | tm aao | 1 | 0 |
| hfad_m1/pk-hfad-1_wo-aaei(came) | 60 | 1 | 56 |  | that aaei(came) | 1 | 0 |
| hfad_m1/pk-hfad-1_wo-aaey | 64 | 2 | 61 | no_hand_stretch | that aaey | 1 | 0 |
| hfad_m1/pk-hfad-1_wo-aaia(came) | 70 | 2 | 67 |  | that aaia(came) | 1 | 0 |
| hfad_m1/pk-hfad-1_wo-gia-tha | 153 | 3 | 149 | joined_2_runs | that gia tha | 1 | 0 |
| person205/pk-hfad-1_aap-ka-nam-kya(what)-hy | 160 | 9 | 147 |  | aap ka name what is | 1 | 0 |
| person205/pk-hfad-1_allah-hm(us)-pr-rehm-amen | 127 | 4 | 114 |  |  | 1 | 0 |
| person205/pk-hfad-1_apna(zati)-kam-kro | 132 | 9 | 118 |  | apna(zati) work kro | 1 | 0 |
| person205/pk-hfad-1_hm(we)-aaein | 83 | 11 | 77 |  | we aaein | 1 | 0 |
| person205/pk-hfad-1_hm(we)-jaein-gy | 117 | 11 | 109 |  | we jaein gy | 1 | 0 |
| person205/pk-hfad-1_hmari-zban-ki-grh-khol | 180 | 16 | 168 |  |  | 1 | 0 |
| person205/pk-hfad-1_hmary-ilm-mein(in)-azafh-amen | 173 | 9 | 159 |  |  | 1 | 0 |
| person205/pk-hfad-1_main(i)-aaun | 87 | 15 | 79 |  | i(me) aaun | 1 | 0 |
| person205/pk-hfad-1_tm-aao | 71 | 6 | 60 |  | tm aao | 1 | 0 |
| person205/pk-hfad-1_wo-aaei(came) | 84 | 10 | 75 |  | that aaei(came) | 1 | 0 |
| person205/pk-hfad-1_wo-aaey | 75 | 7 | 67 |  | that aaey | 1 | 0 |
| person205/pk-hfad-1_wo-aaia(came) | 83 | 4 | 71 |  | that aaia(came) | 1 | 0 |
| person205/pk-hfad-1_wo-gia-tha | 135 | 6 | 125 |  | that gia tha | 1 | 0 |
| person255/pk-hfad-1_aap-ka-nam-kya(what)-hy | 208 | 14 | 199 |  | aap ka name what is | 1 | 0 |
| person255/pk-hfad-1_allah-hm(us)-pr-rehm-amen | 160 | 13 | 152 |  |  | 1 | 0 |
| person255/pk-hfad-1_apna(zati)-kam-kro | 161 | 14 | 153 |  | apna(zati) work kro | 1 | 0 |
| person255/pk-hfad-1_hm(we)-aaein | 123 | 15 | 117 |  | we aaein | 1 | 0 |
| person255/pk-hfad-1_hm(we)-jaein-gy | 181 | 12 | 172 |  | we jaein gy | 1 | 0 |
| person255/pk-hfad-1_hmari-zban-ki-grh-khol | 195 | 12 | 187 |  |  | 1 | 0 |
| person255/pk-hfad-1_hmary-ilm-mein(in)-azafh-amen | 221 | 12 | 212 |  |  | 1 | 0 |
| person255/pk-hfad-1_main(i)-aaun | 98 | 11 | 92 |  | i(me) aaun | 1 | 0 |
| person255/pk-hfad-1_tm-aao | 95 | 10 | 83 |  | tm aao | 1 | 0 |
| person255/pk-hfad-1_wo-aaei(came) | 97 | 11 | 88 |  | that aaei(came) | 1 | 0 |
| person255/pk-hfad-1_wo-aaey | 91 | 16 | 85 |  | that aaey | 1 | 0 |
| person255/pk-hfad-1_wo-aaia(came) | 99 | 15 | 89 |  | that aaia(came) | 1 | 0 |
| person255/pk-hfad-1_wo-gia-tha | 168 | 10 | 162 |  | that gia tha | 1 | 0 |

## 6. Cut-point plots

Random clips (seed 20261201), 4 per signer where that many exist, PNGs in `data/qc/psl_sent/segments/` (not in git). Blue = left wrist, red = right wrist (height in shoulder widths, 0 = shoulder line, about -1.5 = hips). Thick green line = sign_start, thick black dashed line = sign_end, thin dash-dot lines = core_start / core_end, grey bands = the raised stretches the rule saw, dotted horizontal lines = the "up" thresholds, small squares at the bottom = frames in which MediaPipe found that hand.


| clip_id | frames | cut | note | png | looks right? | what the plot shows |
|---|---|---|---|---|---|---|
| hfad_m1/pk-hfad-1_cow | 65 | 1-64 |  | hfad_m1_pk-hfad-1_cow.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_sharpener | 49 | 2-45 |  | hfad_m1_pk-hfad-1_sharpener.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_hadith | 67 | 1-64 |  | hfad_m1_pk-hfad-1_hadith.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_7 | 41 | 2-37 |  | hfad_m1_pk-hfad-1_7.png | NOT LOOKED AT YET |  |
| person205/pk-hfad-1_weak | 66 | 8-58 |  | person205_pk-hfad-1_weak.png | right | Rise starts at 8, hold 20-48, back at rest at 58. |
| person205/pk-hfad-1_chair | 58 | 12-50 |  | person205_pk-hfad-1_chair.png | right | Both wrists rise together from 12 and are back at rest at 50. |
| person205/pk-hfad-1_parrot | 66 | 9-54 |  | person205_pk-hfad-1_parrot.png | right | One-handed, rise from 9, down at 54. |
| person205/pk-hfad-1_faisalabad | 63 | 9-55 |  | person205_pk-hfad-1_faisalabad.png | right | Both hands, rise from 9, down at 55. |
| person255/pk-hfad-1_punish | 71 | 11-63 |  | person255_pk-hfad-1_punish.png | right | Both hands, two peaks of the right wrist then a long lower hold with both hands; all inside. End is where both wrists are back at rest. |
| person255/pk-hfad-1_faisal-mosque | 69 | 9-60 |  | person255_pk-hfad-1_faisal-mosque.png | right | Both hands rise from 9 and are down at 60. |
| person255/pk-hfad-1_5 | 63 | 13-56 |  | person255_pk-hfad-1_5.png | right | One-handed, rise from 13, down at 56. |
| person255/pk-hfad-1_grey | 84 | 17-76 |  | person255_pk-hfad-1_grey.png | right | One-handed, rise from 17, long hold, down at 76. |
| psl_dict/435-cartoon | 254 | 135-218 | repetition_2_of_2 | psl_dict_435-cartoon.png | right | Second repetition kept (136-214 up). The first repetition (41-113) looks the same. The slow drift in frames 0-15 (fade-in) is ignored. |
| psl_dict/5312-wait | 273 | 38-126 | repetition_1_of_2 | psl_dict_5312-wait.png | right | First repetition: right wrist up from 39, left joins at 90, both down at 125. |
| psl_dict/1162-friday | 320 | 43-156 | repetition_1_of_2 | psl_dict_1162-friday.png | right | First repetition. The jump of both wrists in frames 0-10 and after 310 (fade in / out, no hand found) is ignored. |
| psl_dict/2861-dog | 213 | 42-100 | repetition_1_of_2 | psl_dict_2861-dog.png | right but generous | First repetition (50-94 up). The cut starts about 6 frames (0.25 s) early because the left wrist drifts up slowly before the sign. |

### Hard cases (picked by rule, not at random)

Every rule-cut clip of an HFAD signer that has a note (starts_up, ends_up, joined runs), the clip with the smallest and the largest kept share per signer, the two dictionary clips whose two repetitions differ most in length, and the first real sentence of each signer.

| clip_id | why picked | frames | cut | png | looks right? | what the plot shows |
|---|---|---|---|---|---|---|
| hfad_m1/pk-hfad-1_apostle | note no_hand_stretch | 63 | 0-61 | hard_hfad_m1_pk-hfad-1_apostle.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_beverage | note no_hand_stretch;starts_up | 46 | 0-43 | hard_hfad_m1_pk-hfad-1_beverage.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_cauliflower | note no_hand_stretch | 64 | 1-63 | hard_hfad_m1_pk-hfad-1_cauliflower.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_celebration | note no_hand_stretch | 59 | 0-56 | hard_hfad_m1_pk-hfad-1_celebration.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_chana-chaat | note no_hand_stretch;starts_up | 63 | 0-60 | hard_hfad_m1_pk-hfad-1_chana-chaat.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_collection | note no_hand_stretch;ends_up | 48 | 2-47 | hard_hfad_m1_pk-hfad-1_collection.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_conversation | note no_hand_stretch;ends_up | 43 | 0-42 | hard_hfad_m1_pk-hfad-1_conversation.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_coriander | note no_hand_stretch | 85 | 0-84 | hard_hfad_m1_pk-hfad-1_coriander.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_cow-meat | note no_hand_stretch | 94 | 0-91 | hard_hfad_m1_pk-hfad-1_cow-meat.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_diary | note no_hand_stretch;starts_up | 47 | 0-44 | hard_hfad_m1_pk-hfad-1_diary.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_emergency | note no_hand_stretch | 67 | 1-62 | hard_hfad_m1_pk-hfad-1_emergency.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_fasting | note no_hand_stretch | 39 | 1-36 | hard_hfad_m1_pk-hfad-1_fasting.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_feast | note no_hand_stretch | 56 | 0-51 | hard_hfad_m1_pk-hfad-1_feast.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_flour | note no_hand_stretch | 50 | 1-47 | hard_hfad_m1_pk-hfad-1_flour.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_frock | note no_hand_stretch | 65 | 1-64 | hard_hfad_m1_pk-hfad-1_frock.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_from | note no_hand_stretch;starts_up | 45 | 0-40 | hard_hfad_m1_pk-hfad-1_from.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_gaein | note no_hand_stretch;starts_up | 52 | 0-51 | hard_hfad_m1_pk-hfad-1_gaein.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_goat-meat | note no_hand_stretch | 92 | 1-89 | hard_hfad_m1_pk-hfad-1_goat-meat.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_gujarat | note no_hand_stretch;starts_up | 50 | 0-47 | hard_hfad_m1_pk-hfad-1_gujarat.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_half-an-hour | note no_hand_stretch;ends_up | 47 | 1-46 | hard_hfad_m1_pk-hfad-1_half-an-hour.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_hospital | note no_hand_stretch;starts_up | 58 | 0-54 | hard_hfad_m1_pk-hfad-1_hospital.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_infidel | note no_hand_stretch | 51 | 0-48 | hard_hfad_m1_pk-hfad-1_infidel.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_joke | note no_hand_stretch | 56 | 0-53 | hard_hfad_m1_pk-hfad-1_joke.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_krein | note no_hand_stretch;ends_up | 48 | 2-47 | hard_hfad_m1_pk-hfad-1_krein.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_lentil | note starts_up | 68 | 0-66 | hard_hfad_m1_pk-hfad-1_lentil.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_main(i)-aaun | note no_hand_stretch;starts_up | 70 | 0-66 | hard_hfad_m1_pk-hfad-1_main_i_-aaun.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_maternal-grandfather | note no_hand_stretch;starts_up | 65 | 0-62 | hard_hfad_m1_pk-hfad-1_maternal-grandfather.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_motorcycle | note no_hand_stretch;starts_up | 50 | 0-47 | hard_hfad_m1_pk-hfad-1_motorcycle.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_pleasant | note no_hand_stretch;starts_up | 79 | 0-76 | hard_hfad_m1_pk-hfad-1_pleasant.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_police-officer | note no_hand_stretch;starts_up | 52 | 0-49 | hard_hfad_m1_pk-hfad-1_police-officer.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_punish | note starts_up | 49 | 0-45 | hard_hfad_m1_pk-hfad-1_punish.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_r(double-handed-letter) | note no_hand_stretch | 46 | 2-45 | hard_hfad_m1_pk-hfad-1_r_double-handed-letter_.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_radish | note no_hand_stretch | 70 | 1-67 | hard_hfad_m1_pk-hfad-1_radish.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_rha(-ing-auxiliary-verb) | note no_hand_stretch;starts_up | 59 | 0-56 | hard_hfad_m1_pk-hfad-1_rha_-ing-auxiliary-verb_.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_rhin(-ing-auxiliary-verb) | note no_hand_stretch;starts_up | 55 | 0-50 | hard_hfad_m1_pk-hfad-1_rhin_-ing-auxiliary-verb_.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_staffroom | note no_hand_stretch;starts_up | 66 | 0-63 | hard_hfad_m1_pk-hfad-1_staffroom.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_sudden | note no_hand_stretch | 50 | 1-49 | hard_hfad_m1_pk-hfad-1_sudden.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_time | note no_hand_stretch;ends_up | 43 | 1-42 | hard_hfad_m1_pk-hfad-1_time.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_wo-aaey | note no_hand_stretch | 64 | 2-61 | hard_hfad_m1_pk-hfad-1_wo-aaey.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_wo-gia-tha | note joined_2_runs | 153 | 3-149 | hard_hfad_m1_pk-hfad-1_wo-gia-tha.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_z(double-handed-letter) | note starts_up | 48 | 0-44 | hard_hfad_m1_pk-hfad-1_z_double-handed-letter_.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_zakat | note no_hand_stretch | 52 | 0-48 | hard_hfad_m1_pk-hfad-1_zakat.png | NOT LOOKED AT YET |  |
| person255/pk-hfad-1_butter | note starts_up;ends_up | 103 | 0-102 | hard_person255_pk-hfad-1_butter.png | too generous (nothing cut off) | NOT trimmed: the left hand hangs lower after the sign (-1.5) than before it (-1.2), so its starting posture already counts as up. About 10 rest frames at the start and 5 at the end stay in. The sign itself is complete. Flagged starts_up;ends_up. |
| person255/pk-hfad-1_eve(first-woman) | note joined_2_runs | 115 | 11-104 | hard_person255_pk-hfad-1_eve_first-woman_.png | right | Two-part sign: first peak 15-53, dip to -0.9 (not rest), second peak 66-98. Both parts are kept (note joined_2_runs). |
| person255/pk-hfad-1_irrigation | note starts_up | 115 | 0-104 | hard_person255_pk-hfad-1_irrigation.png | start too generous | Start NOT trimmed: about 13 rest frames kept (the left wrist starts a little higher than it ends, so it counts as up from frame 0). End is right. Flagged starts_up. |
| person255/pk-hfad-1_silver | note ends_up | 114 | 15-113 | hard_person255_pk-hfad-1_silver.png | end too generous | Start is right (15). End NOT trimmed: the right wrist comes down at 105 but stops higher than where it started, about 8 rest frames stay in. Flagged ends_up. |
| hfad_m1/pk-hfad-1_it | smallest kept share of hfad_m1 | 41 | 2-33 | hard_hfad_m1_pk-hfad-1_it.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_assembly(congregation) | largest kept share of hfad_m1 | 55 | 0-54 | hard_hfad_m1_pk-hfad-1_assembly_congregation_.png | NOT LOOKED AT YET |  |
| hfad_m1/pk-hfad-1_aap-ka-nam-kya(what)-hy | real sentence | 121 | 1-118 | hard_hfad_m1_pk-hfad-1_aap-ka-nam-kya_what_-hy.png | NOT LOOKED AT YET |  |
| person205/pk-hfad-1_slippers | smallest kept share of person205 | 69 | 14-54 | hard_person205_pk-hfad-1_slippers.png | right | Both hands, rise from 14, down at 54. Short sign, 40 % of the clip is rest. |
| person205/pk-hfad-1_does(krti) | largest kept share of person205 | 80 | 5-75 | hard_person205_pk-hfad-1_does_krti_.png | right | Long one-handed sign with three peaks, rise from 5, down at 75. |
| person205/pk-hfad-1_aap-ka-nam-kya(what)-hy | real sentence | 160 | 9-147 | hard_person205_pk-hfad-1_aap-ka-nam-kya_what_-hy.png | right | Real sentence: the right hand stays up from 10 to 145 (never back to rest between the signs), the whole sentence is one range. |
| person255/pk-hfad-1_trousers | smallest kept share of person255 | 68 | 29-62 | hard_person255_pk-hfad-1_trousers.png | right | Small low sign: both wrists rise only 0.35 shoulder widths, from 29 to 62. The slow drift before 29 is left out. |
| person255/pk-hfad-1_aap-ka-nam-kya(what)-hy | real sentence | 208 | 14-199 | hard_person255_pk-hfad-1_aap-ka-nam-kya_what_-hy.png | right | Real sentence, hand up from 15 to 197, whole sentence kept. |
| psl_dict/8037-good | smallest kept share of psl_dict | 1522 | 372-554 | hard_psl_dict_8037-good.png | right | 120 fps clip, first repetition (387-538 up); the second one (1147-1298) looks the same. |
| psl_dict/1307-pencil | largest kept share of psl_dict | 237 | 132-231 | hard_psl_dict_1307-pencil.png | unsure | Main part 140-200 is inside. The cut also keeps a second bump of the right wrist at 205-225 (a hand was found there). The first repetition has the same kind of bump after it (105-130) but no hand was found there, so it was thrown away. The curve alone cannot say whether the bump belongs to the sign. |
| psl_dict/4079-teacher | 2nd repetition much shorter than the 1st | 239 | 46-138 | hard_psl_dict_4079-teacher.png | unsure but generous | Main part 60-110 is inside. The cut also holds a short bump before (47-55) and one after (118-128). Bumps of the same height without any hand found sit at 8-25 and after 195 and were ignored. |

### Other clips looked at while the rule was being designed

Not a random pick: these are clips where an earlier version of the rule went wrong, plotted again with the final rule.

| clip_id | frames | cut | png | looks right? | what the plot shows |
|---|---|---|---|---|---|
| hfad_m1/pk-hfad-1_1 | 45 | 2-41 | looked_hfad_m1_pk-hfad-1_1.png | right | Right wrist leaves rest at frame 3, holds 8-34, is back down at 41; left wrist never moves. Only 2 rest frames before and 3 after remain in this 45-frame clip. |
| hfad_m1/pk-hfad-1_10 | 43 | 2-39 | looked_hfad_m1_pk-hfad-1_10.png | right | One-handed, rise from frame 3, back at rest level by 39. The wrist is a little higher in frames 0-1 than at 2-3 (out-of-frame wrist estimate), the cut starts at the low point. |
| hfad_m1/pk-hfad-1_100 | 58 | 2-53 | looked_hfad_m1_pk-hfad-1_100.png | right | One-handed, rise from frame 3, hold 12-46, down by 53. |
| person255/pk-hfad-1_ginger | 124 | 11-116 | looked_person255_pk-hfad-1_ginger.png | right | Two-part sign. MediaPipe loses the right hand in the whole second part (frames 55-103), the wrist curve shows it is still up. An earlier version of the rule dropped that part and ended the cut at 70; the final rule keeps it. |
| person205/pk-hfad-1_ginger | 92 | 7-73 | looked_person205_pk-hfad-1_ginger.png | right | Same sign, same shape: high first part, lower second part (50-68) kept. |
| person255/pk-hfad-1_cruelty | 70 | 17-60 | looked_person255_pk-hfad-1_cruelty.png | right but generous | High part 22-41, then a low bump (-0.95) until 58. person205 shows the same low second part for this sign, so it is kept; core_start/core_end (22-41) would cut it off. |
| psl_dict/4072-student | 235 | 131-224 | looked_psl_dict_4072-student.png | unsure | Second repetition, main part 136-200 inside; a bump at 203-215 (hand found) is kept. Between the repetitions there are wrist jumps without any hand found (108-130): the cut does not reach into them any more (an earlier version started at 105). |
| psl_dict/5558-easy | 261 | 141-224 | looked_psl_dict_5558-easy.png | right | Second repetition (146-221). An earlier version kept 35 rest frames before the first repetition because the left wrist, whose hand is never found, drifted; that hand no longer counts. |

