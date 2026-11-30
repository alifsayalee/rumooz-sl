# PSL recording list, first draft (v0)

Made by `scripts/psl_sent/sent_report.py` from `data/sentences/psl_sentences_v0_stats.json` (vocabulary: **word_table**). Full lists: `recording_list_v0.csv`.

## Part (a): words we have NO usable sign for

Where the candidates come from: (i) English words of the 225 real psl.org.pk sentences and of the real HFAD sentences that match no sign, (ii) a hand-written core list of about 400 everyday and classroom words, (iii) words that the sentence templates ask for.

How the count works: while 1,000,000 sentences were written, the writer also drew sentences that need a word without a sign and threw them away. `unlock alone` = how many DIFFERENT thrown-away sentences were missing only this one word; `with others` = missing this word and at least one more. Repeats are removed only among the first 1.2 million thrown-away sentences (memory limit); after that every thrown-away sentence is counted, so large counts are somewhat too high. The run kept 1,958,873 candidates with all signs present. The counts also depend on the weights the writer gave to these words inside the templates: they rank roughly. A count of 0 means: in a list, but no template uses the word yet.

Missing words in all: **209**. Top 100:

| # | word | unlock alone | with others | templates | real test sentences | why / note |
|---|---|---|---|---|---|---|
| 1 | last night | 430569 | 36874 | 7 | 0 | alone it would unlock 430569 of the sentences that were drawn and thrown away, 36874 more together with other missing words (a phrase; `yesterday` + `night` may do) |
| 2 | classmate | 294654 | 30083 | 192 | 0 | alone it would unlock 294654 of the sentences that were drawn and thrown away, 30083 more together with other missing words (the dictionary has colleagues, friend) |
| 3 | can | 171470 | 18793 | 2 | 0 | alone it would unlock 171470 of the sentences that were drawn and thrown away, 18793 more together with other missing words (the verb can (be able to); the dictionary only has can = tin; the dictionary has the spelling with another meaning (can)) |
| 4 | students | 170888 | 20087 | 171 | 0 | alone it would unlock 170888 of the sentences that were drawn and thrown away, 20087 more together with other missing words (plural of an existing sign (student): may need no recording, ask a signer how plurals are shown) |
| 5 | driver | 151873 | 17969 | 179 | 0 | alone it would unlock 151873 of the sentences that were drawn and thrown away, 17969 more together with other missing words (the dictionary has bus driver, rickshaw driver) |
| 6 | have | 130189 | 15204 | 6 | 16 | alone it would unlock 130189 of the sentences that were drawn and thrown away, 15204 more together with other missing words; needed by 16 real test sentence(s) |
| 7 | person | 116864 | 13758 | 175 | 0 | alone it would unlock 116864 of the sentences that were drawn and thrown away, 13758 more together with other missing words (the dictionary has people, man, woman, human) |
| 8 | boys | 108657 | 12216 | 171 | 0 | alone it would unlock 108657 of the sentences that were drawn and thrown away, 12216 more together with other missing words (plural of an existing sign (boy): may need no recording) |
| 9 | girls | 108608 | 12185 | 171 | 0 | alone it would unlock 108608 of the sentences that were drawn and thrown away, 12185 more together with other missing words (plural of an existing sign (girl): may need no recording) |
| 10 | lesson | 53167 | 6867 | 49 | 0 | alone it would unlock 53167 of the sentences that were drawn and thrown away, 6867 more together with other missing words |
| 11 | food | 51718 | 6191 | 66 | 1 | alone it would unlock 51718 of the sentences that were drawn and thrown away, 6191 more together with other missing words; needed by 1 real test sentence(s) |
| 12 | table | 50983 | 7346 | 73 | 0 | alone it would unlock 50983 of the sentences that were drawn and thrown away, 7346 more together with other missing words |
| 13 | listen | 48642 | 5725 | 13 | 0 | alone it would unlock 48642 of the sentences that were drawn and thrown away, 5725 more together with other missing words |
| 14 | small | 44499 | 5965 | 16 | 0 | alone it would unlock 44499 of the sentences that were drawn and thrown away, 5965 more together with other missing words |
| 15 | clean | 38504 | 5273 | 14 | 0 | alone it would unlock 38504 of the sentences that were drawn and thrown away, 5273 more together with other missing words |
| 16 | invite | 36804 | 4226 | 12 | 0 | alone it would unlock 36804 of the sentences that were drawn and thrown away, 4226 more together with other missing words |
| 17 | thank you | 36725 | 4224 | 13 | 0 | alone it would unlock 36725 of the sentences that were drawn and thrown away, 4224 more together with other missing words (a real psl.org.pk entry, but in the test set; psl.org.pk has this only as an entry of its `sentences` category, which the word table keeps as test-only) |
| 18 | bad | 33540 | 4494 | 14 | 0 | alone it would unlock 33540 of the sentences that were drawn and thrown away, 4494 more together with other missing words |
| 19 | meat | 30562 | 3547 | 66 | 0 | alone it would unlock 30562 of the sentences that were drawn and thrown away, 3547 more together with other missing words |
| 20 | short | 30296 | 3866 | 16 | 0 | alone it would unlock 30296 of the sentences that were drawn and thrown away, 3866 more together with other missing words |
| 21 | long | 28357 | 3656 | 10 | 6 | alone it would unlock 28357 of the sentences that were drawn and thrown away, 3656 more together with other missing words; needed by 6 real test sentence(s) |
| 22 | map | 25624 | 3875 | 78 | 0 | alone it would unlock 25624 of the sentences that were drawn and thrown away, 3875 more together with other missing words |
| 23 | grammar | 23158 | 2987 | 48 | 0 | alone it would unlock 23158 of the sentences that were drawn and thrown away, 2987 more together with other missing words |
| 24 | soft | 22989 | 2800 | 10 | 1 | alone it would unlock 22989 of the sentences that were drawn and thrown away, 2800 more together with other missing words; needed by 1 real test sentence(s) |
| 25 | music | 22942 | 2854 | 48 | 0 | alone it would unlock 22942 of the sentences that were drawn and thrown away, 2854 more together with other missing words |
| 26 | empty | 22758 | 2718 | 10 | 0 | alone it would unlock 22758 of the sentences that were drawn and thrown away, 2718 more together with other missing words |
| 27 | full | 22746 | 2787 | 10 | 0 | alone it would unlock 22746 of the sentences that were drawn and thrown away, 2787 more together with other missing words |
| 28 | praise | 22413 | 2442 | 12 | 0 | alone it would unlock 22413 of the sentences that were drawn and thrown away, 2442 more together with other missing words |
| 29 | scissors | 22235 | 3130 | 71 | 0 | alone it would unlock 22235 of the sentences that were drawn and thrown away, 3130 more together with other missing words |
| 30 | box | 21738 | 3129 | 71 | 0 | alone it would unlock 21738 of the sentences that were drawn and thrown away, 3129 more together with other missing words |
| 31 | sweet | 21193 | 2490 | 8 | 0 | alone it would unlock 21193 of the sentences that were drawn and thrown away, 2490 more together with other missing words |
| 32 | miss | 20326 | 2270 | 9 | 0 | alone it would unlock 20326 of the sentences that were drawn and thrown away, 2270 more together with other missing words |
| 33 | room | 18704 | 2187 | 36 | 2 | alone it would unlock 18704 of the sentences that were drawn and thrown away, 2187 more together with other missing words; needed by 2 real test sentence(s) |
| 34 | tasty | 18697 | 2199 | 8 | 0 | alone it would unlock 18697 of the sentences that were drawn and thrown away, 2199 more together with other missing words |
| 35 | spicy | 18695 | 2183 | 8 | 0 | alone it would unlock 18695 of the sentences that were drawn and thrown away, 2183 more together with other missing words |
| 36 | plate | 17155 | 3470 | 68 | 0 | alone it would unlock 17155 of the sentences that were drawn and thrown away, 3470 more together with other missing words |
| 37 | carrom | 15726 | 1476 | 37 | 0 | alone it would unlock 15726 of the sentences that were drawn and thrown away, 1476 more together with other missing words |
| 38 | sharp | 15192 | 1686 | 10 | 0 | alone it would unlock 15192 of the sentences that were drawn and thrown away, 1686 more together with other missing words |
| 39 | window | 14791 | 2674 | 68 | 1 | alone it would unlock 14791 of the sentences that were drawn and thrown away, 2674 more together with other missing words; needed by 1 real test sentence(s) |
| 40 | picture | 14707 | 2344 | 73 | 0 | alone it would unlock 14707 of the sentences that were drawn and thrown away, 2344 more together with other missing words |
| 41 | teach | 14188 | 722 | 12 | 0 | alone it would unlock 14188 of the sentences that were drawn and thrown away, 722 more together with other missing words |
| 42 | spelling | 13833 | 1703 | 47 | 0 | alone it would unlock 13833 of the sentences that were drawn and thrown away, 1703 more together with other missing words |
| 43 | lunch box | 13745 | 2246 | 73 | 0 | alone it would unlock 13745 of the sentences that were drawn and thrown away, 2246 more together with other missing words |
| 44 | clock | 13131 | 2433 | 68 | 0 | alone it would unlock 13131 of the sentences that were drawn and thrown away, 2433 more together with other missing words |
| 45 | daal | 12723 | 1424 | 61 | 0 | alone it would unlock 12723 of the sentences that were drawn and thrown away, 1424 more together with other missing words |
| 46 | blame | 12138 | 1241 | 12 | 0 | alone it would unlock 12138 of the sentences that were drawn and thrown away, 1241 more together with other missing words |
| 47 | salty | 11198 | 993 | 8 | 0 | alone it would unlock 11198 of the sentences that were drawn and thrown away, 993 more together with other missing words |
| 48 | fork | 8621 | 1740 | 68 | 0 | alone it would unlock 8621 of the sentences that were drawn and thrown away, 1740 more together with other missing words |
| 49 | chapter | 7752 | 927 | 34 | 0 | alone it would unlock 7752 of the sentences that were drawn and thrown away, 927 more together with other missing words |
| 50 | toy | 7667 | 1346 | 65 | 0 | alone it would unlock 7667 of the sentences that were drawn and thrown away, 1346 more together with other missing words |
| 51 | basket | 7575 | 1345 | 65 | 0 | alone it would unlock 7575 of the sentences that were drawn and thrown away, 1345 more together with other missing words |
| 52 | essay | 7159 | 879 | 32 | 0 | alone it would unlock 7159 of the sentences that were drawn and thrown away, 879 more together with other missing words |
| 53 | gloves | 7015 | 1379 | 52 | 0 | alone it would unlock 7015 of the sentences that were drawn and thrown away, 1379 more together with other missing words |
| 54 | pants | 6982 | 1293 | 52 | 0 | alone it would unlock 6982 of the sentences that were drawn and thrown away, 1293 more together with other missing words |
| 55 | injection | 6859 | 550 | 21 | 0 | alone it would unlock 6859 of the sentences that were drawn and thrown away, 550 more together with other missing words |
| 56 | charger | 6525 | 1357 | 49 | 0 | alone it would unlock 6525 of the sentences that were drawn and thrown away, 1357 more together with other missing words |
| 57 | radio | 6450 | 1366 | 49 | 0 | alone it would unlock 6450 of the sentences that were drawn and thrown away, 1366 more together with other missing words |
| 58 | fee | 6128 | 912 | 27 | 0 | alone it would unlock 6128 of the sentences that were drawn and thrown away, 912 more together with other missing words |
| 59 | way | 5994 | 813 | 23 | 0 | alone it would unlock 5994 of the sentences that were drawn and thrown away, 813 more together with other missing words |
| 60 | note | 5763 | 730 | 32 | 0 | alone it would unlock 5763 of the sentences that were drawn and thrown away, 730 more together with other missing words |
| 61 | tablet | 5158 | 380 | 21 | 0 | alone it would unlock 5158 of the sentences that were drawn and thrown away, 380 more together with other missing words |
| 62 | afraid | 5128 | 264 | 12 | 1 | alone it would unlock 5128 of the sentences that were drawn and thrown away, 264 more together with other missing words; needed by 1 real test sentence(s) |
| 63 | mask | 5051 | 392 | 21 | 0 | alone it would unlock 5051 of the sentences that were drawn and thrown away, 392 more together with other missing words |
| 64 | floor | 4960 | 714 | 27 | 0 | alone it would unlock 4960 of the sentences that were drawn and thrown away, 714 more together with other missing words |
| 65 | truth | 4862 | 613 | 23 | 0 | alone it would unlock 4862 of the sentences that were drawn and thrown away, 613 more together with other missing words |
| 66 | picnic | 4713 | 709 | 25 | 0 | alone it would unlock 4713 of the sentences that were drawn and thrown away, 709 more together with other missing words |
| 67 | trip | 4598 | 682 | 25 | 0 | alone it would unlock 4598 of the sentences that were drawn and thrown away, 682 more together with other missing words |
| 68 | boots | 4531 | 828 | 52 | 0 | alone it would unlock 4531 of the sentences that were drawn and thrown away, 828 more together with other missing words |
| 69 | scared | 4406 | 247 | 12 | 0 | alone it would unlock 4406 of the sentences that were drawn and thrown away, 247 more together with other missing words |
| 70 | well | 4390 | 242 | 12 | 1 | alone it would unlock 4390 of the sentences that were drawn and thrown away, 242 more together with other missing words; needed by 1 real test sentence(s) |
| 71 | arabic | 4305 | 546 | 32 | 0 | alone it would unlock 4305 of the sentences that were drawn and thrown away, 546 more together with other missing words |
| 72 | rent | 4277 | 682 | 27 | 0 | alone it would unlock 4277 of the sentences that were drawn and thrown away, 682 more together with other missing words |
| 73 | heater | 4006 | 840 | 49 | 0 | alone it would unlock 4006 of the sentences that were drawn and thrown away, 840 more together with other missing words |
| 74 | circle | 3254 | 362 | 32 | 0 | alone it would unlock 3254 of the sentences that were drawn and thrown away, 362 more together with other missing words |
| 75 | tall | 1573 | 58 | 9 | 0 | alone it would unlock 1573 of the sentences that were drawn and thrown away, 58 more together with other missing words |
| 76 | deaf | 1544 | 63 | 8 | 3 | alone it would unlock 1544 of the sentences that were drawn and thrown away, 63 more together with other missing words; needed by 3 real test sentence(s) |
| 77 | fat | 1519 | 73 | 8 | 0 | alone it would unlock 1519 of the sentences that were drawn and thrown away, 73 more together with other missing words |
| 78 | clever | 1514 | 79 | 8 | 0 | alone it would unlock 1514 of the sentences that were drawn and thrown away, 79 more together with other missing words |
| 79 | honest | 1481 | 90 | 8 | 0 | alone it would unlock 1481 of the sentences that were drawn and thrown away, 90 more together with other missing words |
| 80 | thin | 1456 | 77 | 8 | 0 | alone it would unlock 1456 of the sentences that were drawn and thrown away, 77 more together with other missing words |
| 81 | funny | 1451 | 68 | 8 | 0 | alone it would unlock 1451 of the sentences that were drawn and thrown away, 68 more together with other missing words |
| 82 | open | 1390 | 4 | 6 | 0 | alone it would unlock 1390 of the sentences that were drawn and thrown away, 4 more together with other missing words |
| 83 | closed | 1379 | 0 | 4 | 0 | alone it would unlock 1379 of the sentences that were drawn and thrown away |
| 84 | pain | 1366 | 62 | 4 | 0 | alone it would unlock 1366 of the sentences that were drawn and thrown away, 62 more together with other missing words |
| 85 | test | 1357 | 96 | 9 | 1 | alone it would unlock 1357 of the sentences that were drawn and thrown away, 96 more together with other missing words; needed by 1 real test sentence(s) |
| 86 | cold | 1273 | 80 | 4 | 1 | alone it would unlock 1273 of the sentences that were drawn and thrown away, 80 more together with other missing words; needed by 1 real test sentence(s) |
| 87 | stomachache | 1258 | 65 | 4 | 0 | alone it would unlock 1258 of the sentences that were drawn and thrown away, 65 more together with other missing words |
| 88 | cooking | 1076 | 47 | 7 | 0 | alone it would unlock 1076 of the sentences that were drawn and thrown away, 47 more together with other missing words |
| 89 | reading | 1058 | 49 | 7 | 0 | alone it would unlock 1058 of the sentences that were drawn and thrown away, 49 more together with other missing words |
| 90 | checkup | 982 | 59 | 3 | 2 | alone it would unlock 982 of the sentences that were drawn and thrown away, 59 more together with other missing words; needed by 2 real test sentence(s) |
| 91 | yoga | 978 | 43 | 7 | 0 | alone it would unlock 978 of the sentences that were drawn and thrown away, 43 more together with other missing words |
| 92 | writer | 867 | 19 | 4 | 0 | alone it would unlock 867 of the sentences that were drawn and thrown away, 19 more together with other missing words |
| 93 | player | 836 | 26 | 4 | 0 | alone it would unlock 836 of the sentences that were drawn and thrown away, 26 more together with other missing words |
| 94 | barber | 792 | 26 | 4 | 0 | alone it would unlock 792 of the sentences that were drawn and thrown away, 26 more together with other missing words |
| 95 | drum | 679 | 24 | 5 | 0 | alone it would unlock 679 of the sentences that were drawn and thrown away, 24 more together with other missing words |
| 96 | piano | 619 | 24 | 5 | 0 | alone it would unlock 619 of the sentences that were drawn and thrown away, 24 more together with other missing words |
| 97 | hammer | 593 | 53 | 27 | 0 | alone it would unlock 593 of the sentences that were drawn and thrown away, 53 more together with other missing words |
| 98 | saw | 421 | 40 | 25 | 0 | alone it would unlock 421 of the sentences that were drawn and thrown away, 40 more together with other missing words |
| 99 | screwdriver | 401 | 33 | 27 | 0 | alone it would unlock 401 of the sentences that were drawn and thrown away, 33 more together with other missing words |
| 100 | second | 264 | 6 | 1 | 0 | alone it would unlock 264 of the sentences that were drawn and thrown away, 6 more together with other missing words (only "second position" / "second time") |

## Part (b): frequent lemmas with only ONE signer

Recording these with more people adds the most variety to the stitched sentences. Signer counts come from `psl_word_table.csv` (`n_signers_total`). One-signer lemmas in the sentence file: **4860**. Top 100:

| # | lemma | sentences with it | rank among all lemmas | reason |
|---|---|---|---|---|
| 1 | like | 107855 | 9 | in 107855 of 1000000 sentences (rank 9 of all lemmas), only one signer |
| 2 | yesterday | 105536 | 10 | in 105536 of 1000000 sentences (rank 10 of all lemmas), only one signer |
| 3 | want | 55944 | 14 | in 55944 of 1000000 sentences (rank 14 of all lemmas), only one signer |
| 4 | but | 53545 | 15 | in 53545 of 1000000 sentences (rank 15 of all lemmas), only one signer |
| 5 | father | 50250 | 18 | in 50250 of 1000000 sentences (rank 18 of all lemmas), only one signer |
| 6 | this | 32198 | 27 | in 32198 of 1000000 sentences (rank 27 of all lemmas), only one signer |
| 7 | why | 28087 | 31 | in 28087 of 1000000 sentences (rank 31 of all lemmas), only one signer |
| 8 | read | 25410 | 33 | in 25410 of 1000000 sentences (rank 33 of all lemmas), only one signer |
| 9 | need | 25298 | 34 | in 25298 of 1000000 sentences (rank 34 of all lemmas), only one signer |
| 10 | buy | 23751 | 36 | in 23751 of 1000000 sentences (rank 36 of all lemmas), only one signer |
| 11 | bring | 21757 | 40 | in 21757 of 1000000 sentences (rank 40 of all lemmas), only one signer |
| 12 | because | 21428 | 41 | in 21428 of 1000000 sentences (rank 41 of all lemmas), only one signer |
| 13 | learn | 20953 | 42 | in 20953 of 1000000 sentences (rank 42 of all lemmas), only one signer |
| 14 | eat | 18310 | 46 | in 18310 of 1000000 sentences (rank 46 of all lemmas), only one signer |
| 15 | than | 18186 | 47 | in 18186 of 1000000 sentences (rank 47 of all lemmas), only one signer |
| 16 | more | 18028 | 48 | in 18028 of 1000000 sentences (rank 48 of all lemmas), only one signer |
| 17 | cousin | 17600 | 49 | in 17600 of 1000000 sentences (rank 49 of all lemmas), only one signer |
| 18 | best friend | 17199 | 50 | in 17199 of 1000000 sentences (rank 50 of all lemmas), only one signer |
| 19 | should | 16760 | 51 | in 16760 of 1000000 sentences (rank 51 of all lemmas), only one signer |
| 20 | about | 14706 | 57 | in 14706 of 1000000 sentences (rank 57 of all lemmas), only one signer |
| 21 | study | 13197 | 59 | in 13197 of 1000000 sentences (rank 59 of all lemmas), only one signer |
| 22 | neighbour | 11660 | 61 | in 11660 of 1000000 sentences (rank 61 of all lemmas), only one signer |
| 23 | show | 10932 | 63 | in 10932 of 1000000 sentences (rank 63 of all lemmas), only one signer |
| 24 | write | 10056 | 67 | in 10056 of 1000000 sentences (rank 67 of all lemmas), only one signer |
| 25 | elder brother | 9895 | 71 | in 9895 of 1000000 sentences (rank 71 of all lemmas), only one signer |
| 26 | elder sister | 9693 | 78 | in 9693 of 1000000 sentences (rank 78 of all lemmas), only one signer |
| 27 | cook | 8963 | 80 | in 8963 of 1000000 sentences (rank 80 of all lemmas), only one signer |
| 28 | child | 8822 | 81 | in 8822 of 1000000 sentences (rank 81 of all lemmas), only one signer |
| 29 | where | 8378 | 85 | in 8378 of 1000000 sentences (rank 85 of all lemmas), only one signer |
| 30 | parents | 8105 | 87 | in 8105 of 1000000 sentences (rank 87 of all lemmas), only one signer |
| 31 | drink | 7521 | 90 | in 7521 of 1000000 sentences (rank 90 of all lemmas), only one signer |
| 32 | children | 7481 | 92 | in 7481 of 1000000 sentences (rank 92 of all lemmas), only one signer |
| 33 | live | 7378 | 93 | in 7378 of 1000000 sentences (rank 93 of all lemmas), only one signer |
| 34 | park [buildings-places] | 7366 | 94 | in 7366 of 1000000 sentences (rank 94 of all lemmas), only one signer |
| 35 | send | 7179 | 97 | in 7179 of 1000000 sentences (rank 97 of all lemmas), only one signer |
| 36 | understand | 7035 | 99 | in 7035 of 1000000 sentences (rank 99 of all lemmas), only one signer |
| 37 | playground | 6920 | 100 | in 6920 of 1000000 sentences (rank 100 of all lemmas), only one signer |
| 38 | please | 6772 | 101 | in 6772 of 1000000 sentences (rank 101 of all lemmas), only one signer |
| 39 | kitchen | 6503 | 103 | in 6503 of 1000000 sentences (rank 103 of all lemmas), only one signer |
| 40 | wear | 6490 | 104 | in 6490 of 1000000 sentences (rank 104 of all lemmas), only one signer |
| 41 | speak | 6065 | 106 | in 6065 of 1000000 sentences (rank 106 of all lemmas), only one signer |
| 42 | shopkeeper | 5784 | 112 | in 5784 of 1000000 sentences (rank 112 of all lemmas), only one signer |
| 43 | sleep | 5751 | 113 | in 5751 of 1000000 sentences (rank 113 of all lemmas), only one signer |
| 44 | draw | 5534 | 114 | in 5534 of 1000000 sentences (rank 114 of all lemmas), only one signer |
| 45 | meet | 5462 | 115 | in 5462 of 1000000 sentences (rank 115 of all lemmas), only one signer |
| 46 | tired | 5354 | 118 | in 5354 of 1000000 sentences (rank 118 of all lemmas), only one signer |
| 47 | homework | 5333 | 119 | in 5333 of 1000000 sentences (rank 119 of all lemmas), only one signer |
| 48 | tutor | 5288 | 120 | in 5288 of 1000000 sentences (rank 120 of all lemmas), only one signer |
| 49 | brother in law (sala) | 5179 | 122 | in 5179 of 1000000 sentences (rank 122 of all lemmas), only one signer |
| 50 | grandson (maternal) | 5155 | 124 | in 5155 of 1000000 sentences (rank 124 of all lemmas), only one signer |
| 51 | father in law | 5143 | 126 | in 5143 of 1000000 sentences (rank 126 of all lemmas), only one signer |
| 52 | grandmother (maternal) | 5105 | 130 | in 5105 of 1000000 sentences (rank 130 of all lemmas), only one signer |
| 53 | granddaughter (maternal) | 5087 | 132 | in 5087 of 1000000 sentences (rank 132 of all lemmas), only one signer |
| 54 | coach | 5083 | 133 | in 5083 of 1000000 sentences (rank 133 of all lemmas), only one signer |
| 55 | cricket [sports-games] | 5080 | 134 | in 5080 of 1000000 sentences (rank 134 of all lemmas), only one signer |
| 56 | grandfather (maternal) | 5073 | 136 | in 5073 of 1000000 sentences (rank 136 of all lemmas), only one signer |
| 57 | brother in law | 5070 | 137 | in 5070 of 1000000 sentences (rank 137 of all lemmas), only one signer |
| 58 | sick | 5054 | 139 | in 5054 of 1000000 sentences (rank 139 of all lemmas), only one signer |
| 59 | boss | 5020 | 140 | in 5020 of 1000000 sentences (rank 140 of all lemmas), only one signer |
| 60 | grandson (paternal) | 5018 | 141 | in 5018 of 1000000 sentences (rank 141 of all lemmas), only one signer |
| 61 | daily | 4979 | 143 | in 4979 of 1000000 sentences (rank 143 of all lemmas), only one signer |
| 62 | granddaughter (paternal) | 4977 | 144 | in 4977 of 1000000 sentences (rank 144 of all lemmas), only one signer |
| 63 | daughter in law | 4965 | 145 | in 4965 of 1000000 sentences (rank 145 of all lemmas), only one signer |
| 64 | water | 4940 | 146 | in 4940 of 1000000 sentences (rank 146 of all lemmas), only one signer |
| 65 | think | 4875 | 150 | in 4875 of 1000000 sentences (rank 150 of all lemmas), only one signer |
| 66 | bicycle | 4418 | 158 | in 4418 of 1000000 sentences (rank 158 of all lemmas), only one signer |
| 67 | run | 4377 | 160 | in 4377 of 1000000 sentences (rank 160 of all lemmas), only one signer |
| 68 | price | 4363 | 161 | in 4363 of 1000000 sentences (rank 161 of all lemmas), only one signer |
| 69 | math | 4317 | 164 | in 4317 of 1000000 sentences (rank 164 of all lemmas), only one signer |
| 70 | celebrate | 4229 | 166 | in 4229 of 1000000 sentences (rank 166 of all lemmas), only one signer |
| 71 | sometimes | 4182 | 168 | in 4182 of 1000000 sentences (rank 168 of all lemmas), only one signer |
| 72 | football | 4145 | 171 | in 4145 of 1000000 sentences (rank 171 of all lemmas), only one signer |
| 73 | ride | 4094 | 172 | in 4094 of 1000000 sentences (rank 172 of all lemmas), only one signer |
| 74 | nurse | 4088 | 174 | in 4088 of 1000000 sentences (rank 174 of all lemmas), only one signer |
| 75 | visit | 3809 | 178 | in 3809 of 1000000 sentences (rank 178 of all lemmas), only one signer |
| 76 | computer | 3783 | 179 | in 3783 of 1000000 sentences (rank 179 of all lemmas), only one signer |
| 77 | afternoon | 3748 | 182 | in 3748 of 1000000 sentences (rank 182 of all lemmas), only one signer |
| 78 | finish | 3543 | 188 | in 3543 of 1000000 sentences (rank 188 of all lemmas), only one signer |
| 79 | lend | 3431 | 192 | in 3431 of 1000000 sentences (rank 192 of all lemmas), only one signer |
| 80 | swim | 3383 | 193 | in 3383 of 1000000 sentences (rank 193 of all lemmas), only one signer |
| 81 | take | 3359 | 195 | in 3359 of 1000000 sentences (rank 195 of all lemmas), only one signer |
| 82 | big | 3291 | 196 | in 3291 of 1000000 sentences (rank 196 of all lemmas), only one signer |
| 83 | hockey | 3285 | 197 | in 3285 of 1000000 sentences (rank 197 of all lemmas), only one signer |
| 84 | explain | 3236 | 199 | in 3236 of 1000000 sentences (rank 199 of all lemmas), only one signer |
| 85 | money | 3226 | 201 | in 3226 of 1000000 sentences (rank 201 of all lemmas), only one signer |
| 86 | everybody | 3192 | 202 | in 3192 of 1000000 sentences (rank 202 of all lemmas), only one signer |
| 87 | sit | 3173 | 204 | in 3173 of 1000000 sentences (rank 204 of all lemmas), only one signer |
| 88 | become | 3136 | 206 | in 3136 of 1000000 sentences (rank 206 of all lemmas), only one signer |
| 89 | guests | 3108 | 209 | in 3108 of 1000000 sentences (rank 209 of all lemmas), only one signer |
| 90 | pray | 3024 | 211 | in 3024 of 1000000 sentences (rank 211 of all lemmas), only one signer |
| 91 | class | 3022 | 212 | in 3022 of 1000000 sentences (rank 212 of all lemmas), only one signer |
| 92 | hungry | 2872 | 219 | in 2872 of 1000000 sentences (rank 219 of all lemmas), only one signer |
| 93 | karachi | 2866 | 220 | in 2866 of 1000000 sentences (rank 220 of all lemmas), only one signer |
| 94 | win | 2822 | 222 | in 2822 of 1000000 sentences (rank 222 of all lemmas), only one signer |
| 95 | sign (language) | 2806 | 223 | in 2806 of 1000000 sentences (rank 223 of all lemmas), only one signer |
| 96 | old | 2800 | 224 | in 2800 of 1000000 sentences (rank 224 of all lemmas), only one signer |
| 97 | forget | 2799 | 225 | in 2799 of 1000000 sentences (rank 225 of all lemmas), only one signer |
| 98 | ask | 2798 | 226 | in 2798 of 1000000 sentences (rank 226 of all lemmas), only one signer |
| 99 | feed | 2782 | 227 | in 2782 of 1000000 sentences (rank 227 of all lemmas), only one signer |
| 100 | expensive | 2777 | 228 | in 2777 of 1000000 sentences (rank 228 of all lemmas), only one signer |
