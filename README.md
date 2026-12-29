# FashionAI

**An exploratory research prototype for fashion product discovery and recommendation decisions.** Built by Aya Mamchouqi with AI-assisted code and documentation.

FashionAI asks how product images, descriptions and historical purchases might help people find relevant items while helping retailers understand recommendation trade-offs. It currently has two separate experimental tracks: recommendation-policy comparisons on historical H&M transactions, and exact-product image retrieval on a small Amazon Berkeley Objects (ABO) catalogue. A policy interface and local shopper/search demos make the methods inspectable. These tracks are not yet one integrated recommender.

> **Status:** exploratory offline research and UX prototypes. This is not a deployed store, a published paper, or evidence of increased sales.

## Research at a glance

| Track | What is measured | Current evidence and limits |
| --- | --- | --- |
| Retail recommendation policies | Later-purchase overlap for fixed recommendation slots | In one development week, a repeat/new mixture reached 4.85% overall Recall@12 and 1.89% new-item Recall@12, versus 4.94% and 1.64% for recent repeats. Historical purchases do not establish what shoppers saw or whether sales improved. |
| Visual product discovery | Whether an alternate catalogue view retrieves the same item | In a 200-item ABO gallery, padding improved Hit@1 from 72% to 78% on 50 alternate-view queries. Three gallery items were dressers and one query was a dresser. The corrected 197-shoe gallery later reached 79.6% Hit@1 on 49 already inspected shoe queries. These are distinct test conditions, not a controlled improvement or consumer-photo evidence. |

The open research direction spans **business analytics** (retailer objectives and evaluation), **software engineering** (reproducible, inspectable prototypes) and **deep learning** (image and text representations). Next questions include category coverage, when a search should say “no match,” evaluation on realistic shopper photos, and testing whether retailer decisions improve. These are proposed directions, not completed findings or claims of novelty.

## Try it without a dataset

Python 3.10+ and the standard library are enough. From this folder:

```bash
python3 fashionai.py --demo
open reports/demo/report.html
```

The included [fictional baseline report](examples/fictional/report.html) previews the report layout. Its numbers come from invented transactions and are **not H&M research findings**. On systems without the macOS `open` command, open the HTML file in a browser manually.

## Run the checks and visual demo

On macOS or Linux, start from a fresh checkout with Python 3.13. The package versions in `requirements-visual.txt` match a tested Apple Silicon environment; installation on other platforms may require a compatible PyTorch wheel. The first visual run downloads FashionCLIP model weights, so allow time and network access.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-visual.txt
.venv/bin/python -m unittest discover -s tests -v
```

For the visual demo, put a few JPG, PNG or WebP product photos you are allowed to use in `data/images/`. Give each file a unique product ID as its filename, such as `data/images/shoe001.jpg`. Then:

```bash
.venv/bin/python visual_search.py index --images data/images --device cpu
.venv/bin/python visual_search.py serve --images data/images --device cpu
```

Open `http://127.0.0.1:8765/`, upload an image and inspect the nearest catalogue results. The server continues until Ctrl+C. On an Apple Silicon Mac with MPS available, use `--device mps` in **both** commands instead. Your photos and index stay local and are ignored by Git; the commands do not fetch a product dataset. The visual search is exploratory and does not verify that a returned item is the exact product.

## What has been built?

| Component | Purpose |
| --- | --- |
| `fashionai.py` | Chronological bestseller baseline and Recall@12/NDCG@12 report |
| `compare.py`, `rolling_evaluation.py` | Category preferences, diversity policies, repeat baseline and rolling weeks |
| `discovery_evaluation.py`, `mixture_evaluation.py` | Separate repeat from first-observed article purchases and test fixed slot mixtures |
| `copurchase_evaluation.py`, `neighbor_budget_evaluation.py` | Learn item-to-item co-purchases and compare 0, 3, 6 or 12 neighbor positions |
| `attribution_evaluation.py` | Count how many suggestions and matches came from neighbors versus popularity fallback |
| `content_evaluation.py` | Compare TF-IDF product-description similarity with popular unseen products under fixed 12-slot budgets; a baseline for later pretrained models |
| `fashionclip_evaluation.py` | Evaluate frozen pretrained FashionCLIP *text* features against the same content policy; no fine-tuning or images in this experiment |
| `visual_search.py` | Local photo upload and similarity search over a small authorized image folder; frozen FashionCLIP *image* features |
| `visual_evaluation.py` | Evaluate exact article retrieval from separately photographed, locally labelled query images; outputs private Hit@K and MRR@12 results |
| `abo_pilot.py` | Prepare a small, separate cross-view product retrieval pilot from official Amazon Berkeley Objects metadata and selected 256px images |
| `abo_footwear_gallery.py` | Build a shoe-only demo gallery from an existing pilot without downloading or copying images |
| `visual_reliability.py`, `abo_no_match.py` | Inspect labelled match and no-match search scores before considering a rejection rule |
| `visual_error_review.py` | Create a private local HTML page to inspect failed image matches from the ABO pilot |
| `visual_padding_evaluation.py`, `abo_holdout.py` | Compare a fixed aspect-preserving image policy with the frozen image baseline, then validate on new alternate-view queries |
| `policy_lab.py` | Local retailer-facing policy interface using measured aggregate results |
| `shopper_demo.py` | Local fictional shopper profiles with real catalogue names; generated output stays local |

The current shopper preview uses **invented shopper histories** and real H&M article metadata. It is generated locally after the researcher obtains the dataset. It is not included in this public code package.

## What did the pilot find?

In one September 2020 development week, a validation-selected repeat/new mixture had 4.85% overall Recall@12 and 1.89% new-item Recall@12, compared with 4.94% and 1.64% for a recent-repeat baseline. In four examined weeks, using up to 12 co-purchase neighbors performed worse on new-item Recall@12 than popularity-only unseen recommendations in three weeks. These comparisons are **exploratory**: periods were repeatedly inspected, and historical purchases do not reveal what shoppers saw.

Working notes, experiment logs and proposal drafts are kept locally by the researcher. The proposed research question remains open to supervisor feedback.

## Reproduce with your own authorized H&M download

1. Read and accept the [H&M competition rules](https://www.kaggle.com/c/h-and-m-personalized-fashion-recommendations/rules) yourself.
2. Obtain `transactions_train.csv` and `articles.csv` from the [competition data page](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data).
3. Put them in `data/raw/`, then run:

```bash
python3 fashionai.py --transactions data/raw/transactions_train.csv --articles data/raw/articles.csv --cutoff 2020-09-16 --lookback 28 --test-days 7 --sample-percent 10 --output reports/hm
python3 neighbor_budget_evaluation.py --data-dir data/raw --output reports/neighbor_budget
python3 content_evaluation.py --data-dir data/raw --output reports/content
python3 policy_lab.py --results reports/neighbor_budget/results.json --output reports/policy_lab.html
python3 shopper_demo.py --data-dir data/raw --output reports/shopper_demo.html
```

Open the resulting local HTML files in `reports/`. The transaction file is large; some runs scan it in full. The researcher keeps additional experiment guides locally.

Run the checks with `python3 -m unittest discover -s tests -v`.

## Local visual search prototype

Use a small folder of product photos you are authorized to use. Each JPG, PNG or WebP filename stem is its unique article ID, for example `data/images/0915526001.jpg`. Product photos, uploaded queries, the image index and real-data reports remain on your computer. This is a historical/local catalogue search, not a live shop. The full H&M image archive is large; a few photos suffice to try the interface.

To display optional H&M article names, add `--articles data/raw/articles.csv` to the serve command after obtaining that file under the competition rules. For aspect-preserving image preprocessing, pass `--preprocess square-pad` to both index and serve and use a separate `--cache` path.

For an outfit photo, drag a box around the item you want to find; clear the selection to search the full photo. The index command computes image embeddings once and saves them under the ignored `reports/` directory. Run it again after changing images. With no article CSV, filenames label results. Similarity does not prove a product is an exact match, in stock or suited to an outfit.

For a separate visual-retrieval check, put independently taken or authorized alternate photos in `data/queries/` and create an ignored `data/evaluation/visual_pairs.csv` with `query_file,article_id` columns. Each article ID must be present in the indexed gallery. Then run:

```bash
.venv/bin/python visual_evaluation.py --images data/images --queries data/queries --labels data/evaluation/visual_pairs.csv --device mps
```

This writes private Hit@1/5/12 and MRR@12 results under `reports/visual_evaluation/`. The script rejects byte-identical catalogue/query photos. Report the number and provenance of genuine query photos: running the search on its indexed images only proves that it can retrieve itself. Image retrieval scores and historical purchase recall are different tasks.

If you lack alternate images of the same H&M item, `abo_pilot.py` can create a separate pilot from [Amazon Berkeley Objects](https://amazon-berkeley-objects.s3.amazonaws.com/index.html) listings and selected small images. Read the dataset license and attribution terms first. The pilot uses two catalogue views per item, so it measures cross-view exact-item retrieval, **not** shopper-photo retrieval or H&M purchase outcomes. Dataset metadata, images, labels and results stay local under ignored `data/abo/` and `reports/`.

An aspect-preserving image option uses white padding to keep tall or wide products in view before FashionCLIP encoding. In a 200-item ABO development gallery with 50 inspected alternate-view queries, Hit@1 was 62% for the original full-photo encoding and 68% with padding. On 50 new alternate-view queries against that same gallery, the scores were 72% and 78%, respectively. These small tests show an improvement for this specific cross-view sample, **not** a guarantee for consumer photos, other brands or larger catalogues. Reproduce with `visual_padding_evaluation.py`; `abo_holdout.py` prepares the new queries locally.

**Sample correction:** A substring check accidentally admitted three `DRESSER` items into this 200-item gallery; the other 197 are shoes. Each 50-query set included one dresser. The reported scores describe that historical, mixed gallery and must not be presented as general fashion performance. The type check now uses exact product types. For a shoe-only demo using the already downloaded photos, run:

```bash
.venv/bin/python abo_footwear_gallery.py
.venv/bin/python visual_search.py index --images data/abo/footwear_gallery --cache reports/abo/footwear_padded.npz --preprocess square-pad --device mps
.venv/bin/python visual_search.py serve --images data/abo/footwear_gallery --cache reports/abo/footwear_padded.npz --preprocess square-pad --device mps --port 8767
```

This filtered gallery is a *different* 197-item search space; the 62% and 78% results above cannot be reused as scores for it. It contains no clothing images. To measure it, select shoe-only labelled queries and rerun the evaluation with this gallery and a separate report. It still ranks the nearest available images, so an unrelated upload may produce poor matches; visually inspect results rather than treating them as verified products.

If you prepared the local ABO holdout and no-match sample below, the 49 known shoe matches have labels in `data/abo/no_match/positive_pairs.csv`. Evaluate the **same padded index and query preprocessing** used by the shoe-only demo:

```bash
.venv/bin/python visual_evaluation.py --images data/abo/footwear_gallery --queries data/abo/pilot/queries_holdout --labels data/abo/no_match/positive_pairs.csv --cache reports/abo/footwear_padded.npz --preprocess square-pad --output reports/abo/footwear_known_matches.json --device mps
```

This gives a descriptive score for the 197-shoe catalogue; it is not comparable to the earlier 200-item score as a controlled model improvement. These holdout photos have already been inspected during development, so use new, separately labelled photos for a final unbiased evaluation. The query and gallery must use the same `--preprocess` setting as the saved index.

On that inspected set, the shoe-only run returned the correct product first for 39 of 49 queries (Hit@1 79.6%), within five for 46 of 49 (Hit@5 93.9%), and within twelve for 47 of 49 (Hit@12 95.9%). This describes exact-product retrieval among the available 197 catalogue shoes, not match reliability for arbitrary uploads.

The next reliability experiment is `visual_reliability.py`. Supply independently photographed, labelled positive queries and a separate folder of no-match queries with no exact product in the indexed gallery. It reports the top similarity score for each photo and the ranges for each group, **without selecting a threshold**. Use the same `--images`, `--cache`, and `--preprocess` values as the demo, plus `--positive-queries`, `--positive-labels`, and `--negative-queries`. Keep its output in the ignored `reports/` folder. A confidence rule needs a larger, representative development set and a separate holdout; a cosine score is not a probability.

To make a small *shoe versus other shoe* no-match diagnostic from the same ABO metadata, `abo_no_match.py` selects 30 product IDs outside the existing 197-item gallery and downloads only their small primary photos. It also filters the old holdout labels to the 49 shoe matches. The source archives must already be under `data/abo/source/`. This is a catalogue-photo diagnostic, not a validation on shopper photos. Run locally:

```bash
.venv/bin/python abo_no_match.py --count 30
.venv/bin/python visual_reliability.py --images data/abo/footwear_gallery --cache reports/abo/footwear_padded.npz --preprocess square-pad --positive-queries data/abo/pilot/queries_holdout --positive-labels data/abo/no_match/positive_pairs.csv --negative-queries data/abo/no_match/negative_queries --output reports/abo/no_match_scores.json --device mps
```

The score ranges may overlap: if they do, a single cutoff can reject valid matches or accept unrelated shoes. The report counts correct first results and gives descriptive AUCs for the top similarity score and the gap between the first and second scores. Both compare correct first results against wrong first results and absent products. Neither AUC is a shopper-facing confidence value; a large gap may still belong to the wrong product. These holdout positive photos have already been used to evaluate the padded encoding, so treat this as exploratory analysis. Gather separate labelled development and final test sets before tuning or claiming a reliable no-match threshold.

### Fresh shoe test

After choosing the padded 197-shoe setup, prepare a separate test from products not used as queries in either earlier ABO pilot or holdout. `abo_fresh_test.py` selects up to 40 other gallery shoes with independent alternate views and 30 absent shoe products distinct from the earlier no-match sample. It uses the existing ABO metadata and downloads only their small photos. Keep the test uninspected until the evaluation settings are fixed; it is still catalogue-view retrieval, not a shopper-photo test. Do not tune padding, scores, or a rejection threshold using these results and then report the same test as independent.

```bash
.venv/bin/python abo_fresh_test.py --positive-count 40 --negative-count 30
.venv/bin/python visual_evaluation.py --images data/abo/footwear_gallery --queries data/abo/fresh_test/positive_queries --labels data/abo/fresh_test/positive_pairs.csv --cache reports/abo/footwear_padded.npz --preprocess square-pad --output reports/abo/fresh_shoe_retrieval.json --device mps
.venv/bin/python visual_reliability.py --images data/abo/footwear_gallery --cache reports/abo/footwear_padded.npz --preprocess square-pad --positive-queries data/abo/fresh_test/positive_queries --positive-labels data/abo/fresh_test/positive_pairs.csv --negative-queries data/abo/fresh_test/negative_queries --output reports/abo/fresh_shoe_reliability.json --device mps
```

Report the number of labelled matches, gallery size and Hit@K from the first evaluation. The second command reports score overlap and descriptive AUCs for top similarity and the top-two score gap, including separate margin AUCs against wrong catalogue products and absent products. A combined AUC can hide different behavior in those two groups. Comparing signals on this evaluated set is exploratory; it does not turn scores into probabilities or select a no-match cutoff. Keep `data/abo/` and `reports/abo/` private. If an older run already used some of these product IDs as queries, record that limitation and prepare another test rather than calling this one untouched.

After generating the two private reports, run `.venv/bin/python visual_experiment_summary.py` to create an aggregate-only Markdown summary in the ignored `reports/abo/` directory. It checks the query ranks and gallery counts agree between reports. Review the summary yourself before sharing any figures.

### Selective retrieval experiment

The previous 40-match/30-absent evaluation has been inspected and cannot be used to choose a cutoff and then claim an independent test. The following script deterministically selects unused catalogue shoe products and previously unused absent shoes. It prepares **separate private sets of 20 known and 20 absent queries each**; it reuses the same 197-shoe gallery and downloads only new query photos. The test set must remain uninspected until the development cutoff is fixed.

```bash
.venv/bin/python abo_selective_sets.py
.venv/bin/python visual_reliability.py --images data/abo/footwear_gallery --cache reports/abo/footwear_padded.npz --preprocess square-pad --positive-queries data/abo/selective/development/positive_queries --positive-labels data/abo/selective/development/positive_pairs.csv --negative-queries data/abo/selective/development/negative_queries --output reports/abo/selective_development.json --device mps
.venv/bin/python selective_retrieval_evaluation.py --development reports/abo/selective_development.json --output reports/abo/selective_policy.json --max-error-accept-rate 0.1
.venv/bin/python visual_reliability.py --images data/abo/footwear_gallery --cache reports/abo/footwear_padded.npz --preprocess square-pad --positive-queries data/abo/selective/test/positive_queries --positive-labels data/abo/selective/test/positive_pairs.csv --negative-queries data/abo/selective/test/negative_queries --output reports/abo/selective_test.json --device mps
.venv/bin/python selective_retrieval_evaluation.py --development reports/abo/selective_development.json --policy reports/abo/selective_policy.json --test reports/abo/selective_test.json --output reports/abo/selective_result.json
```

The offline evaluator first saves a fixed top-two gap cutoff based on development only, maximizing correct accepted matches subject to accepting at most 10% of incorrect or absent development queries. Only then should you run the test scoring and report its coverage and accepted correct, wrong, and absent counts. It can choose to reject everything if the small development set offers no safe cutoff. The scripts check that both reports used the same index and disjoint product IDs, and the saved policy is tied to the development report's SHA-256 hash. **Do not change the cutoff or rule after seeing test results and then report the same test as independent.** This is a small catalogue-view experiment, not shopper-photo validation; it does not automatically switch on rejection in the demo. Keep all generated photos and reports private.

To try the *already fixed* policy in the local shoe demo, pass the private policy file to `serve` with the same gallery, cache and preprocessing used for the experiment:

```bash
.venv/bin/python visual_search.py serve --images data/abo/footwear_gallery --cache reports/abo/footwear_padded.npz --preprocess square-pad --selective-policy reports/abo/selective_policy.json --device mps --port 8767
```

This optional experimental mode checks the policy against the exact index bytes before starting. A top-two score gap at or below the development cutoff produces a **No clear match** message and no result cards; a larger gap shows the usual ranked results. Without `--selective-policy`, the demo always shows nearest images. A rejected query does not prove the product is absent, and an accepted result is not a verified match. The small catalogue-view test does not establish reliability for shopper photos, larger catalogues, clothing categories, or a different image index. Rebuild and re-evaluate a policy on fresh labelled data before applying it to any other catalogue.

### Local brand catalogue snapshot

If you do not yet have brand data, start with a **small private pilot** using photos you own or are authorized to use. For example, collect 20–50 distinct products and a separate view of each product as a query. Include more than one category if you want to study category filtering. Keep a record of who selected the products and how the query views were taken; a convenient or studio-only sample will not represent all shopper photos. Do not collect customer faces, personal information, or private brand inventory without permission.

After placing one product image per article in `data/brand/images/`, create a private template with its filename stems as IDs:

```bash
.venv/bin/python brand_pilot_prepare.py --images data/brand/images --output-dir data/brand
```

Fill **every** product fact, stock quantity, price and currency in `data/brand/products.csv` yourself. The helper leaves them blank deliberately; the demo refuses incomplete rows. Once you have independent photos in `data/brand/queries/`, create the query template without replacing the product file:

```bash
.venv/bin/python brand_pilot_prepare.py --images data/brand/images --queries data/brand/queries --output-dir data/brand --labels-only
```

Fill the known `article_id` and optional shopper-selected category in `data/brand/labels.csv` yourself. The helper rejects byte-for-byte copies of catalogue photos; it does not verify that a different photo depicts the same product. It never guesses a label or overwrites a prior template. If you have both sets of photos at the start, omit `--labels-only` and use `--images` and `--queries` together to generate both files. These private CSVs are ignored by Git. Then index, run the demo, and evaluate the labelled queries as described below.

For a brand-shaped demo, create a **private** CSV with exactly these columns: `article_id,name,category,variant,season,available_qty,price,currency`. Every indexed image must have one row; `article_id` matches the filename stem. `available_qty` is a nonnegative whole number, `price` is a nonnegative amount with at most two decimal places, and `currency` is a three-letter uppercase code. [A fictional CSV example](examples/fictional/brand_catalogue.csv) uses invented names, prices, and quantities; supply your own authorized product photos named `shoe001.jpg` and `shoe002.jpg` to try it. Those example values are not a real brand's inventory.

```bash
.venv/bin/python visual_search.py index --images data/brand/images --cache reports/brand/index.npz --device cpu
.venv/bin/python visual_search.py serve --images data/brand/images --cache reports/brand/index.npz --brand-catalogue data/brand/products.csv --device cpu --port 8768
```

Fill the generated template, or copy the example CSV to `data/brand/products.csv` if you did not generate one, and replace its rows with IDs for **all** images in your chosen folder. The demo ranks only rows with `available_qty` greater than zero and shows the local name, category, variant, and price. In brand mode, a category selector lists only categories with available items. Choosing one restricts retrieval to that category; "All available categories" searches across them. The shopper chooses the category manually: the model does not recognize a garment type or verify the selection. It is a static snapshot: changes to inventory require restarting the server with an updated CSV, and a displayed quantity does not confirm live stock. Do not combine this mode with `--selective-policy`: removing or filtering images changes the score gap, so the old shoe cutoff is not valid for the filtered gallery. This is the start of a retailer-facing catalogue layer, not a stock integration or sales-impact measurement.

### Evaluate a brand catalogue snapshot

Before interpreting a brand demo, measure exact-item retrieval with **separately photographed and labelled** product photos. Create a private CSV with exactly `query_file,article_id,selected_category`. Put each query photo in a separate `data/brand/queries/` directory. `article_id` is its known product in the indexed gallery. Leave `selected_category` empty to search all available items, or enter a category exactly as a shopper would select it in the demo. Every labelled product must be available in the snapshot and belong to its selected category. Do not use copies of the gallery photos as queries.

```csv
query_file,article_id,selected_category
shoe_side_view.jpg,shoe001,Footwear
shoe_on_foot.jpg,shoe001,
```

After indexing the same images used by the brand demo, run:

```bash
.venv/bin/python brand_retrieval_evaluation.py --images data/brand/images --queries data/brand/queries --labels data/brand/labels.csv --cache reports/brand/index.npz --brand-catalogue data/brand/products.csv --output reports/brand/retrieval.json --device cpu
```

Use the same `--preprocess` option as the index and demo if it is `square-pad`. The private report includes overall and per-selection Hit@1/5/12, the candidate count for each query, and fingerprints of the index and effective availability/category filter. A category result assumes the shopper selected the correct category; it does not evaluate automatic garment classification. This evaluates only **known, available exact matches**, not no-match detection, shopper satisfaction, sales, or how well the model handles other brands. Record the gallery and query sizes when sharing results. Keep the labelled photos, product snapshot, and report in ignored `data/` and `reports/` folders.

### Catalogue-gap feedback (local prototype)

To let a shopper explicitly describe an item the local brand catalogue did not satisfy, add a private log path to the brand `serve` command above:

```bash
.venv/bin/python visual_search.py serve --images data/brand/images --cache reports/brand/index.npz --brand-catalogue data/brand/products.csv --feedback-log reports/brand/requests.jsonl --device cpu --port 8768
```

After searching, the shopper can choose a category (including "Other / not carried") and submit a short description. The page links to `http://127.0.0.1:8768/insights`, which counts repeated descriptions. A local merchant can review each distinct description as **needs review**, **covered by available item** (requiring an article ID from the current snapshot), or **possible assortment gap**. The dashboard shows distinct descriptions in each review state and offers a **private CSV download** with category, normalized description, submission count, manual status, linked article ID, and a flag when that item is no longer available in the current snapshot. Open that CSV only on a trusted machine; it contains shoppers' own words. The latest manual decision is stored separately in `reports/brand/requests.reviews.jsonl`; the original feedback remains intact. These are **explicit, unverified submissions and manual assessments**, not an automatic assessment of missing products, unique shoppers, sales, or demand. The app does not save the upload, shopper identity or search result in the feedback log. Do not enter personal information. Both logs and the dashboard stay on this computer; the server binds to localhost and has no account system. Do not expose this demo to the public internet. `reports/` is ignored by Git. The other category choices come from the currently available snapshot, and changing that snapshot requires a restart. This feedback can motivate a future research study of whether search misses improve catalogue decisions, but it has not yet been validated with a brand.

Open `http://127.0.0.1:8768/` for the brand snapshot command above. The earlier shoe-only example uses port 8767; keep separate indexes for different galleries.

## Data, scope and research integrity

The Kaggle competition permits noncommercial research use but restricts redistribution of competition data. The repository's `.gitignore` excludes raw files, generated real-data reports, CSVs, and credentials. Do not commit product-level extracts, article metadata, customer IDs, or generated shopper previews. The public example uses only fictional data.

“New” means an article ID not bought earlier in the supplied history. It does not mean the shopper had never seen it; another variant can share its name. Recall measures later purchase overlap, not causal discovery, satisfaction, stock clearance, profit, or revenue. Deep learning, actual shopper testing and inventory-aware decisions are future work, not current results.

The project documents AI assistance and should be reviewed and adapted by its researcher. Supervisor alignment is provisional; no supervision, publication, novelty, or endorsement is claimed.

## License

Copyright 2026 Aya Mamchouqi. The original code and documentation in this repository are licensed under the [Apache License, Version 2.0](LICENSE). The H&M and ABO datasets, product images, and pretrained FashionCLIP model are third-party materials governed by their own terms; this repository's license does not grant rights to them.

The raw dataset, product images, generated real-data reports and private working notes must stay local. Review staged files before publishing future changes.
