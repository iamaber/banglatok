# Training corpora

## Original corpus

The corpus tools store raw files in `data/raw/` and processed splits in `data/processed/`. Git ignores both directories because they contain large third-party datasets. `sources.lock.json` records each download URL, exact byte count and SHA-256 checksum. `bntok fetch` downloads files that match the manifest and rejects changed content. It keeps an unfinished download as `<file>.part`, reconnects while data still arrives, and continues from that file on the next run. `bntok prepare` verifies the manifest before reading data.

| Source | Included material | Attribution and license evidence |
|---|---|---|
| BanglaTLit, pinned Git commit | Romanized records plus nonempty Bengali paired fields; official held-out CSVs reserved through grouped splitting | Upstream repository includes MIT notice, retained at `raw/banglatlit/LICENSE`; source content aggregates third-party comments and datasets. MIT repository metadata is not an independent audit of every original contributor's rights. |
| Wikimedia Wikipedia, `20231101.bn` | Both raw shards downloaded; deterministic approximately 20% article sample, up to ten substantial paragraphs per article used | [Dataset card](https://huggingface.co/datasets/wikimedia/wikipedia): CC BY-SA 3.0 / GFDL. Original article URLs and contributor and license notices retained per record. Preserve applicable attribution and share-alike terms when distributing adapted corpus text. |
| Tatoeba via ManyThings | Bengali–English sentences and English side of French–English sentences | [Download page](https://www.manythings.org/anki/); each archive includes `_about.txt` identifying CC BY 2.0 and per-row attribution retained in every processed record. French text is not used. |

The processed training, validation and test splits are published at [iamaber/banglatok-training-corpus](https://huggingface.co/datasets/iamaber/banglatok-training-corpus), with per-row attribution and a hash manifest. Raw snapshots remain local. The text has not undergone a comprehensive rights or privacy audit. Do not treat the repository's software license as a blanket license for corpus redistribution; the dataset card retains source-specific terms and the limitations above.

`bntok prepare` applies NFC and whitespace normalization. It discards records shorter than 12 or longer than 2,000 normalized runes. It also excludes records with replacement-character corruption, recognizable email addresses, Bangladeshi phone-number patterns or simple credential assignments. These filters do not remove all personally identifiable information. The tool preserves punctuation, case, emoji, joiners, spelling variation and combining marks in retained text.

Before assigning splits, `bntok prepare` groups paired records and paragraphs from the same article. It ignores case, spacing and punctuation when comparing duplicate keys, but keeps them in the output. For records with at least 12 whitespace-separated words, it also compares 64-bit bag-of-words SimHashes with a maximum Hamming distance of three. This approximation can miss variants or group unrelated records that share common wording. The tool does not compare meaning or map between scripts to find duplicates. Official test assignments take precedence over official validation assignments. The tool hashes the remaining groups into training, validation and test splits at 96%, 2% and 2%. The final counts differ from the official counts because the tool excludes records to prevent overlap and assigns additional groups to validation and test.

The corpus tools generate no synthetic transliteration. BanglaDual is excluded because its upstream sources overlap and its natural or synthetic provenance needs further audit. `BanglaTLit-PT.txt` is not double-counted beside its training CSV. Raw licenses and attribution remain in the checksum-locked source files.

| Training bucket | Records | Normalized characters |
|---|---:|---:|
| Bangla | 173,108 | 43,368,936 |
| English | 166,936 | 5,252,680 |
| Banglish | 218,723 | 16,946,172 |
| Code-mixed script proxy | 4,709 | 400,072 |
| Total | 563,476 | 65,967,860 |

Validation contains 14,779 records, and the frozen test split contains 16,712. The corpus tools check test records only for split integrity. Reported tokenizer screening uses validation. Both splits contain held-out groups from source datasets used in training.

The proposed weighted mixture oversamples the small code-mixed bucket. Additional naturally authored code-mixed and target-domain records are the highest-priority corpus expansion.

## Added data in the bundled models

Both bundled models train on more than this corpus. Both add Ben-10 dialect speech transcripts, FeniVerse and BD-Dialect dialect text, a private internal dataset used with the data owner's permission, and synthetic Banglish written from Ben-10 and private internal sentences. `bn-bpe-28k` also adds Global Voices Bengali and Storybooks Bangladesh text. The maintainers deduplicated the added data against the frozen validation and test splits and the evaluation holdouts. [MODELS.md](../docs/MODELS.md) lists the counts, licenses and checksums.
