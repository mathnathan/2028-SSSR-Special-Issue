# Files from other sources

Two steps read published word norms that belong to other research groups. The folder is empty because each file is to be had from its owners, who keep it up to date and set the terms of its use. The study used the d-ELP with the written permission of its first author. **Nothing else in the repository needs them.** Every table and figure and every number in the paper can be made without them, because the results of these two steps are included in `results/`.

| Save it here as | What it is | Where to get it | Used by |
|---|---|---|---|
| `full_item_level_database.csv` | The developmental English Lexicon Project (d-ELP), one row a word (Compton et al., 2026) | <https://d-elp.org>, under Information and Downloads | `words`, `exploratory` |
| `SUBTLEXus74286wordstextversion.txt` | SUBTLEX-US word frequencies, the text version with 74,286 words (Brysbaert & New, 2009) | <https://www.ugent.be/pp/experimentele-psychologie/en/research/documents/subtlexus> | `words` |
| `main_cyplex79.csv` | CYP-LEX, the words of books read by children aged 7 to 9 (Korochkina et al., 2024) | <https://osf.io/tnu8k> | `words` |
| `ELP.csv` | The English Lexicon Project (Balota et al., 2007), an export of 40,481 words with 35 columns | <https://elexicon.wustl.edu> | `words`, `exploratory` |
| `varcon.txt` | VarCon, British and American spellings (Atkinson & Titze, 2020) | <https://wordlist.aspell.net/varcon-readme/> | `words` |
| `chee_type_consistency.csv` | Spelling–sound consistency norms for 37,677 words (Chee et al., 2020): the sheet "Type Consistency" of the article's supplementary workbook, saved as CSV with its three rows of headings | <https://doi.org/10.3758/s13428-020-01391-7>, supplementary material | `exploratory` |

The English Lexicon Project is a website on which one chooses the columns of an export, so a new export will match ours only if it has the same columns. `words` needs `word` and `MorphSp` (the division of each word into roots and affixes). `exploratory` also needs `Freq_KF`, `OG_N`, `OG_N_H`, `Phono_N_H`, `Semantic_Neighborhood_Density`, `Semantic_Neighbors`, `Body_Object_Interaction`, `Emotional_Dominance`, and the four columns whose names begin with `Assoc_`.

The databases are revised from time to time. These are the SHA-256 checksums of the files we used, by which a copy can be told to be the same:

```
9163465d05e024e7cc0476f63125b025f23ce9c7e921361bf4d9d42f2265caf3  full_item_level_database.csv
c5f86f065fc5d057fbf366433b8c5ca550aa7c24e128362dea4394f2b29c86e4  SUBTLEXus74286wordstextversion.txt
c9ea85878a0d33a6251711d36638fbde515d0d71f51b668bedf42a538643bc57  main_cyplex79.csv
14fe4614cf3805e2bf52e7dad92e5c26445c41d1a704ac87755fb414017509ca  ELP.csv
75af63da46ec12d7eb14b9f1ba8d3898d484dd6872755b73c921b215875a3629  varcon.txt
f54e2b630f71e453a6211afacac06c29e4e3ab9f3666332daa7ddff339c6633c  chee_type_consistency.csv
```

The last file was converted from a workbook, and another program may write its numbers with other digits. The checksum of the workbook itself is `27d9272a67a9be4c27187b0ce05487c2e5252374bd6ffe2f3f2a381d023447b7`.
