# Castle5000 image retrieval

Search 5,000 kitchen images by describing a scene, or ask a question about what happens in the collection. The search tab ranks candidate frames and shows regions that match the query. The Q&A tab returns an answer with the images it used as evidence.

| Mode | Example | What you get |
| --- | --- | --- |
| Known-item search (KIS) | `A man in a striped sweater opens a refrigerator` | Ranked frames, matching regions, and nearby frames from the same event |
| Question answering (QA) | `What are the other people doing while someone opens the refrigerator?` | An answer, source frames, and marked regions when available |

Sample output from the 5,000 images:

| Input | Output |
| --- | --- |
| Search: `A man in a striped sweater opens a refrigerator` (no Gemini key) | 50 ranked frames, starting with `15_2645.jpg`, `09_1574.jpg`, `11_1001.jpg`, `16_2054.jpg`, `09_985.jpg` |
| Q&A: `Trong ảnh có một người cầm máy tính đưa thẳng vào camera, có tổng bao nhiêu người?` | `4 người`, evidence frame `13_341.jpg` with four boxes |

Gemini's wording and its choice of frame can change between runs.

## How it works

The team uses SigLIP 2 for image retrieval in both KIS and Q&A. The [search history](docs/SEARCH_HISTORY.md) records the query and ranked image IDs for evaluation after the competition.

One diagram for the whole system. KIS turns the query into conditions and ranks frames; QA calls KIS with the scene part of the question and reasons over the frames KIS returns.

```mermaid
flowchart TB
    subgraph KIS["KIS · image search"]
        direction LR
        K1["Query<br/>(VI or EN)"] --> K2["LLM extracts the scene,<br/>conditions and optional time cues"]
        K2 --> K3["SigLIP 2 scores each frame<br/>with metadata matches"]
        K3 --> KT["Add time score when enabled"]
        KT --> K4["Keep one frame per event"]
        K4 --> K5["Region check of<br/>details and conditions"]
        K5 --> K6["Ranked frames<br/>(top 50)"]
        K6 -->|"LLM filter on"| K7["LLM checks within original<br/>ranks 1 to N"]
        K7 --> K8["Show matches first<br/>and hide rejected frames"]
        K6 -->|"LLM filter off"| K9["Show original ranking"]
    end
    subgraph QA["QA · question answering"]
        direction LR
        Q1["Question"] --> Q2["LLM plans: type,<br/>scene part, asked part"]
        Q4["LLM reads the frames in order<br/>(DINO boxes for counts)"] --> Q5["First frame confirmed<br/>as the moment"]
        Q5 --> Q6["Answer + evidence"]
        Q2 -->|"distinct people,<br/>whole session"| R1["About 18 frames<br/>picked from metadata"]
        R1 --> R2["LLM compares people<br/>across the frames"]
        R2 --> R3["Duplicates checked<br/>on the machine"]
        R3 -->|"count + boxes"| Q6
    end
    Q2 -->|"calls KIS with<br/>the scene part"| K2
    K6 -->|"frames in<br/>search order"| Q4
    Q2 -.->|"asked part"| Q4
    D[("Frames, indexes,<br/>metadata")] -.-> K3
    D -.->|"capture times from filenames"| KT
    D -.-> R1
    K8 -->|"submit a frame"| X["DRES"]
    K9 -->|"submit a frame"| X
    Q6 -->|"submit a short answer"| X
```

- **KIS.** Gemini extracts the target scene, visual conditions and optional time cues. SigLIP 2 and metadata score each frame. When enabled, capture time, before/after evidence and event boundaries add to the score before one frame per event is selected. The region index then checks visual details and conditions. The optional LLM filter is limited to original ranks 1 through N (4 by default). Matches move up and rejected frames are hidden with their original ranks available in the UI.
- **QA about one moment** (count, colour, action, yes or no). Only the scene part goes to KIS, exactly as if typed into the search tab, and QA skips the KIS check because it reads the frames itself. The first frame confirmed as the moment answers the asked part: a count covers everyone of that kind in the frame, and a yes or no question gets yes or no.
- **Distinct people in the whole session.** This branch does not use KIS. The people list is saved in `runtime-data/qa-people-roster.json`, so the answer stays the same until that file is deleted; it can still be off by a few people, so check the tiles marked "nghi trùng".
- **Most people at once.** Q&A reads the 16 frames the metadata marks as busiest and answers "at least N".

The [system diagrams](docs/so-do-he-thong/index.html) show the same paths in more detail (in Vietnamese).

## Set up and run

### 1. Requirements

64-bit Python 3.13, Git and Git LFS. About 20 GB of free disk space (the clone, data, model weights and Python environment take about 13 GB after the first start). A GPU is not needed. The first run needs internet access to install dependencies and download model weights.

### 2. Clone and fetch the data

**Windows (PowerShell)**

```powershell
git lfs install
$env:GIT_LFS_SKIP_SMUDGE = "1"
git clone https://github.com/nguyenanfms/castle5000-image-retrieval.git
Remove-Item Env:GIT_LFS_SKIP_SMUDGE
cd castle5000-image-retrieval
git lfs pull --include="runtime/castle5000-media.zip,runtime/castle5000-siglip2.zip"
git lfs ls-files --size
```

**macOS or Linux**

```sh
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/nguyenanfms/castle5000-image-retrieval.git
cd castle5000-image-retrieval
git lfs pull --include="runtime/castle5000-media.zip,runtime/castle5000-siglip2.zip"
git lfs ls-files --size
```

The two archives total about 2.1 GB and hold the 5,000 images, every index and the image metadata, so nothing has to be rebuilt. An asterisk next to each of them in the Git LFS listing means it is available locally.

**If you already have the 5,000 images**, download only the indexes and image metadata (about 0.7 GB). Replace the `git lfs pull` line above with this one:

```sh
git lfs pull --include="runtime/castle5000-siglip2.zip"
```

Then create `runtime-data/images/` inside the repository and copy the 5,000 `.jpg` files directly into it. The first start makes the thumbnails.

### 3. Add your Gemini keys

The launcher creates `.env` from [`.env.example`](.env.example) on the first run; you can also copy it yourself. Put your [Google AI Studio keys](https://aistudio.google.com/apikey) in one array, which Q&A and the search planner share:

```dotenv
QA_ENABLED=true
GEMINI_API_KEYS=["key_1","key_2","key_3"]
```

The first key is used first; when it hits a quota, is overloaded or returns 401, the app moves to the next one. To add a key, add one more item to the array (one key per Google Cloud project spreads the quota). `SEARCH_PLAN_API_KEY` is optional and gives image search its own key, tried before the array.

Restart the app after editing `.env`. Keys stay in your local `.env`, which Git ignores, and the browser never sees them. Without keys, image search still works; the page marks the two Gemini steps, **Hiểu câu** and **LLM kiểm**, as not configured, and Q&A is unavailable.

### 4. Start the app (demo DRES)

**Windows (PowerShell)**

```powershell
powershell -ExecutionPolicy Bypass -File .\start.ps1
```

**macOS or Linux**

```sh
sh start.sh
```

The launcher creates `.venv`, installs the requirements, extracts the archives into `runtime-data/` and starts a mock DRES on port 8090. The first run also downloads SigLIP 2 (about 4.3 GB) and Grounding DINO (about 660 MB) into `.cache/huggingface/`; later runs start in a minute or two.

When the terminal prints the app URL, open the [search page](http://127.0.0.1:8000/search-v2/), choose **Demo** and sign in with `student` / `student`. The [health endpoint](http://127.0.0.1:8000/health) should show `images: 5000` and `region_ready: true`. Press Ctrl+C in the terminal to stop.

| Option | Use |
| --- | --- |
| `--port 8005 --dres-port 8095` | Ports 8000 or 8090 are already in use |
| `--prepare` | Extract the data into `runtime-data/` and exit without starting the app |

### 5. Run against the competition DRES

Set these values in `.env` (the evaluation ID can stay empty: you pick the Run ID after signing in):

```dotenv
DRES_BASE_URL=https://your-dres-host       # without /api/v2
SESSION_SECRET=any_long_random_string
QA_LOCAL_MODE=false
DRES_DEMO_ENABLED=false                    # optional: hide the Demo choice at sign-in
```

Then start with `--real-dres`, which skips the mock DRES:

```powershell
powershell -ExecutionPolicy Bypass -File .\start.ps1 --real-dres
```

```sh
sh start.sh --real-dres
```

Open the search page, choose **Thi thật**, sign in with the account the organizers gave you and select the Run ID.

### 6. Choose the model (optional)

**Cấu hình LLM** in the header sets the provider and model for KIS and QA separately: Gemini API, a local Ollama, or any OpenAI-compatible server. **Kiểm tra khởi tạo** sends one test request before you save. The choice is stored in `runtime-data/llm-ui-config.json`, never in `.env`.

Ollama is found on its own: the dialog checks the URL in `.env`, then `OLLAMA_HOST`, then `127.0.0.1:11434`, lists the installed models (models that read images first, which QA needs) and fills in the model and base URL when you pick Ollama. To use it, install [Ollama](https://ollama.com/download), run `ollama pull qwen2.5vl:7b`, and reopen the dialog.

### 7. Search from the command line

Run the commands in steps 7 to 9 from the repository directory, after step 4 has created `.venv` and `runtime-data/`. They use the Python inside `.venv`; on macOS or Linux, write `.venv/bin/python` instead of `.venv\Scripts\python.exe`.

Search with an English description:

```powershell
.venv\Scripts\python.exe tools/query_local.py "a man in a striped sweater opens a refrigerator" --top-k 5
```

```text
0.1995	15_2645.jpg
0.1901	09_1574.jpg
0.1850	11_1001.jpg
0.1818	16_2054.jpg
0.1801	09_985.jpg
```

### 8. Evaluate and test

Recompute P@K, R@K, MAP, MRR, nDCG and Hit@K from the saved run on the 50 KIS queries. This needs no model, key or GPU:

```powershell
.venv\Scripts\python.exe tools/recompute_kis_metrics.py
```

`before` is the run with temporal scoring off and `after` is the run with it on. Hit@10, Hit@50 and Hit@100 are 26%, 40% and 50% before, and 28%, 44% and 54% after. Hit@K is the share of queries with at least one correct frame in the top K.

To repeat the run itself, with Gemini planning the queries (needs a key):

```powershell
.venv\Scripts\python.exe -m tools.evaluate_kis_temporal --live-planner --dataset experiments/evaluation/kis_castle5000_50.json --output output/evaluation/kis50-new-run.json
```

To get the numbers above without a key, replay the query plans that Gemini wrote for the saved run:

```powershell
.venv\Scripts\python.exe -m tools.evaluate_kis_temporal --live-planner --dataset experiments/evaluation/kis_castle5000_50.json --plans-from output/evaluation/kis50-llm-planner-no-verify.json --output output/evaluation/kis50-replay.json
```

Add `--limit 2` for a quick check, `--resume` to continue an unfinished report, or `--verify-images 10` to let Gemini check the top frames too. Replace `--live-planner` with `--offline` to run without a key, using time cues extracted locally. Without `--dataset`, the tool expects a DRES export of the competition, which is not in this repository.

In the app, temporal scoring is on by default. Set `SEARCH_TEMPORAL_ENABLED=false` in `.env` and restart to turn it off.

Run the tests (the JavaScript tests need Node.js):

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-regions.txt
.venv\Scripts\python.exe -m pytest backend/tests
node backend/tests/test_evidence_overlay.js
node backend/tests/test_qa_side_tabs.js
node backend/tests/test_verify_order.js
```

### 9. Rebuild the indexes (optional)

The archives already contain every index, so you only need this after changing the images. `--prepare` puts the images in `runtime-data/images/`.

The rebuild and packaging tools work in `data/`. Link it to the extracted data once, so a rebuilt index replaces the one the app uses:

```powershell
New-Item -ItemType Junction -Path data -Target runtime-data
```

```sh
ln -s runtime-data data
```

Whole-image index (writes `data/index.faiss`, `data/ids.json` and thumbnails):

```powershell
.venv\Scripts\python.exe tools/build_index.py --images-dir runtime-data/images --out-dir data --model ViT-SO400M-16-SigLIP2-384 --pretrained webli
```

A CPU needs hours for 5,000 images. [`Castle5000_SigLIP_Index.ipynb`](notebooks/Castle5000_SigLIP_Index.ipynb) builds the same index on a Kaggle GPU.

The region index holds 160,000 boxes and needs a GPU. Run [`Castle5000_SigLIP_Regions.ipynb`](notebooks/Castle5000_SigLIP_Regions.ipynb) on Kaggle; its first cell lists the inputs. `tools/build_region_index.py` builds the older CLIP region index and needs `requirements-regions.txt`.

`tools/package_release.py` packs the new files into `runtime/castle5000-siglip2.zip`.

## Asking questions

| Question form | Example | What the app does |
| --- | --- | --- |
| A described moment, then a question | `Trong ảnh có một người cầm máy tính đưa thẳng vào camera, có tổng bao nhiêu người?` | Finds the frame showing that moment and answers about that frame. "Tổng" there counts everyone in the frame, not the whole session. |
| A whole-session count | `Có bao nhiêu người tham gia buổi thu dữ liệu này?` | Compares people across about 18 frames chosen for coverage. Open **Xem đối tượng** to check each person's box; tiles marked "nghi trùng" may be the same person. This count varies between runs by a few people. |
| The most people at once | `Có tối đa bao nhiêu người cùng xuất hiện trong bếp một lúc?` | Reads the most crowded frames and answers "at least N". |

Clicking a person or object under **Xem đối tượng** opens its frame with only that box. In search results, the image viewer splits its checks into tabs: **Kiểm chứng** (Gemini's verdict and each condition), **Điều kiện** (matched regions) and **Lân cận** (nearby frames, also ← →).

## Cost and caching

Measured from `output/qa-api.log` (246 QA questions and 95 checked searches, retries and key fallbacks included):

| Request | Gemini calls | Time |
| --- | --- | --- |
| QA question | about 15 on average (median 9, 90% of questions at most 26) | median 56 s |
| Whole-session people count | about 20 the first time, then 0 (the roster is saved) | about 20 to 30 s |
| KIS search | 1 to understand the query + about 2.4 to check the top frames | a few seconds |

Repeated requests reuse earlier results where the table says so. A free Q&A question reads its frames again each time, so its answer can vary:

| Cache | Kept in | Cleared by |
| --- | --- | --- |
| Search results | memory, 256 queries | restarting the app |
| Query understanding (KIS) | `output/search-history-plans.sqlite3` | deleting the file |
| Frame checks (KIS) | memory, 64 requests | restarting the app |
| QA answers about one opened image | memory, 128 answers for 10 minutes | waiting 10 minutes or restarting |
| Whole-session roster | `runtime-data/qa-people-roster.json` | deleting the file |

The search history (`output/search-history.sqlite3`, about 1 MB a day of heavy use) keeps everything by default. Set `SEARCH_HISTORY_KEEP_DAYS=7` in `.env` to keep only the last 7 days; old entries are removed once a day, except searches you graded in **Nhật ký** (they feed MRR and Hit@K). `output/qa-api.log` already rotates at 3 × 2 MB.

Search blends the planner's English caption and the typed query (`SEARCH_ORIGINAL_WEIGHT=0.5`) for queries without a time plan. A time plan scores the target caption and temporal evidence separately. The optional Gemini filter checks within the first N original results.

When you have already found the frame in the search tab, open it and use **Hỏi về ảnh này**: QA then answers about that frame only. A free QA question reads frames in the search tab's order and answers from the first one it confirms shows the moment (`QA_SCENE_CHOICE=search_order`, the default). `best_match` instead compares the frames side by side and picks the one closest to the description word for word. When the description is loose, the reader can still reject the frame you know is right.

## Submit answers to DRES

With the demo DRES (step 4), use the demo Run ID for the task you want to try:

| Task | Demo Run ID | Submission |
| --- | --- | --- |
| KIS | `00000000-0000-4000-8000-000000005000` | Submit a selected frame. DRES returns its status. |
| QA | `00000000-0000-4000-8000-000000005001` | Review and submit a short text answer. The competition uses manual grading for QA. |

For the competition server, see step 5.

## Data and code

| Path | What it contains |
| --- | --- |
| [`frontend/`](frontend/) | The one web UI (served at `/search-v2/`): search, Q&A, evidence inspection and submission |
| [`backend/app/`](backend/app/) | FastAPI routes, retrieval, QA, and the DRES client |
| [`runtime/castle5000-media.zip`](runtime/castle5000-media.zip) | 5,000 images and their thumbnails |
| [`runtime/castle5000-siglip2.zip`](runtime/castle5000-siglip2.zip) | Whole-image FAISS index, SigLIP 2 region index, and precomputed image descriptions |
| `runtime-data/` | What the app reads, extracted from the two archives: `images/`, `thumbs/`, `index.faiss`, `regions-siglip2/`, and the image metadata in one file, `image-metadata/metadata.jsonl` |
| [`tools/start_local.py`](tools/start_local.py) | Local startup and archive extraction. Pass `--prepare` to extract the data without starting the app. |
| [`tools/package_release.py`](tools/package_release.py) | Rebuilds runtime archives from prepared data |
| [`experiments/evaluation/`](experiments/evaluation/) | Query sets with accepted frame IDs, including the 50 KIS queries, and the evaluation protocol |
| [`output/evaluation/kis50-llm-planner-no-verify.json`](output/evaluation/kis50-llm-planner-no-verify.json) | Saved top 100 for the 50 queries, with temporal scoring off and on |
| [`notebooks/`](notebooks/) | Kaggle and Colab notebooks that build the indexes, and the earlier RegionCLIP experiments |
| [`backend/tests/`](backend/tests/) | Python and JavaScript tests |

The legacy release uses CLIP ViT-B/32 and RegionCLIP. The launcher uses it when the SigLIP 2 archive is unavailable and the legacy archives and weights are present.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| A ZIP is missing or only contains a Git LFS pointer | Repeat the selective `git lfs pull` from the repository directory. With your own images, check that they are directly inside `runtime-data/images/`. |
| Port 8000 or 8090 is already in use | Add `--port 8005 --dres-port 8095` to the launcher command and open the URL printed in the terminal. |
| `ModuleNotFoundError` when running a tool or the tests | Use the Python inside `.venv`, as in step 7. |
| `Missing index at data\index.faiss` | Your `.env` is older than the current [`.env.example`](.env.example). Copy the six `runtime-data/` paths from it. |
| The region index is unavailable | Check the launcher output and confirm both archives downloaded and extracted. |
| Gemini returns 429 or 503 | Check quota or service availability, or add backup keys. You can keep searching with manual conditions while Gemini is unavailable. |
| A Gemini key returns 401 | The key is invalid or revoked. Replace it in `GEMINI_API_KEYS`; the app already skips to the next key. |
| `.env` fails to load with a parsing error | `GEMINI_API_KEYS` must be a JSON array with double quotes, `["a","b"]`, on one line. |
| An answer looks stale after a code change | Clear the cache that holds it (see Cost and caching). |

## Credits

The DRES integration builds on [`castle5000_contest`](https://github.com/linh222/castle5000_contest). The current release uses [SigLIP 2 SO400M/16 384](https://huggingface.co/timm/ViT-SO400M-16-SigLIP2-384). See [third-party notices](THIRD_PARTY_NOTICES) for model credits and license terms.
