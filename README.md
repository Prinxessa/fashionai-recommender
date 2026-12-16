# FashionAI

**A research prototype for choosing what fashion retailers recommend.** Built by Aya Mamchouqi with AI-assisted code and documentation.

When a store has 12 recommendation positions, should it show familiar purchases, popular products, or new-to-customer articles? FashionAI compares these policies on historical transactions and makes the trade-offs understandable through two local interactive demos.

> **Status:** exploratory offline research and UX prototypes. This is not a deployed store, a published paper, or evidence of increased sales.

## Try it without a dataset

Python 3.10+ and the standard library are enough. From this folder:

```bash
python3 fashionai.py --demo
open reports/demo/report.html
```

The included [fictional baseline report](examples/fictional/report.html) previews the report layout. Its numbers come from invented transactions and are **not H&M research findings**. On systems without the macOS `open` command, open the HTML file in a browser manually.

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
| `abo_pilot.py` | Prepare a small, separate cross-view fashion-product retrieval pilot from official Amazon Berkeley Objects metadata and selected 256px images |
| `visual_error_review.py` | Create a private local HTML page to inspect failed image matches from the ABO pilot |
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

```bash
.venv/bin/python -m pip install pillow numpy torch transformers
.venv/bin/python visual_search.py index --images data/images --device mps
.venv/bin/python visual_search.py serve --images data/images --articles data/raw/articles.csv --device mps
```

Open `http://127.0.0.1:8765/` and upload a garment photo. The first command computes image embeddings once and saves them under the ignored `reports/` directory. Run it again after changing images. The second command keeps the local server running until Ctrl+C; use `--device cpu` if MPS is unavailable. With images of your own and no article CSV, omit `--articles` and the filenames will label results. Similarity does not prove a product is an exact match, in stock or suited to an outfit.

For a separate visual-retrieval check, put independently taken or authorized alternate photos in `data/queries/` and create an ignored `data/evaluation/visual_pairs.csv` with `query_file,article_id` columns. Each article ID must be present in the indexed gallery. Then run:

```bash
.venv/bin/python visual_evaluation.py --images data/images --queries data/queries --labels data/evaluation/visual_pairs.csv --device mps
```

This writes private Hit@1/5/12 and MRR@12 results under `reports/visual_evaluation/`. The script rejects byte-identical catalogue/query photos. Report the number and provenance of genuine query photos: running the search on its indexed images only proves that it can retrieve itself. Image retrieval scores and historical purchase recall are different tasks.

If you lack alternate images of the same H&M item, `abo_pilot.py` can create a separate pilot from [Amazon Berkeley Objects](https://amazon-berkeley-objects.s3.amazonaws.com/index.html) listings and selected small images. Read the dataset license and attribution terms first. The pilot uses two catalogue views per item, so it measures cross-view exact-item retrieval, **not** shopper-photo retrieval or H&M purchase outcomes. Dataset metadata, images, labels and results stay local under ignored `data/abo/` and `reports/`.

## Data, scope and research integrity

The Kaggle competition permits noncommercial research use but restricts redistribution of competition data. The repository's `.gitignore` excludes raw files, generated real-data reports, CSVs, and credentials. Do not commit product-level extracts, article metadata, customer IDs, or generated shopper previews. The public example uses only fictional data.

“New” means an article ID not bought earlier in the supplied history. It does not mean the shopper had never seen it; another variant can share its name. Recall measures later purchase overlap, not causal discovery, satisfaction, stock clearance, profit, or revenue. Deep learning, actual shopper testing and inventory-aware decisions are future work, not current results.

The project documents AI assistance and should be reviewed and adapted by its researcher. Supervisor alignment is provisional; no supervision, publication, novelty, or endorsement is claimed. No code license has yet been selected.

The raw dataset, product images, generated real-data reports and private working notes must stay local. Review staged files before publishing future changes.
