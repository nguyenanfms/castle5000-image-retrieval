# Castle5000 image retrieval

Search 5,000 kitchen images by describing a scene, or ask a question about them.

## Team members

**ramdomly** · DS314.R11

- Đinh Hoàng Phong
- Nguyễn An
- Hoàng Nguyễn Đại An

## Input and output examples

| Mode | Input | Output |
| --- | --- | --- |
| Known-item search (KIS) | `A man in a striped sweater opens a refrigerator` | 50 ranked frames with matching regions and nearby frames from the same event. Without a Gemini key, the list starts with `15_2645.jpg`, `09_1574.jpg`, `11_1001.jpg`, `16_2054.jpg`, `09_985.jpg`. |
| Question answering (QA) | `Trong ảnh có một người cầm máy tính đưa thẳng vào camera, có tổng bao nhiêu người?` | `4 người`, with evidence frame `13_341.jpg` and a box around each person |

Gemini's wording and choice of frame can change between runs.

## Run the app

### 1. Requirements

- 64-bit [Python 3.13](https://www.python.org/downloads/), [Git](https://git-scm.com/downloads) and [Git LFS](https://git-lfs.com/)
- About 20 GB of free disk space; a GPU is not needed
- Internet access for the first start

### 2. Clone and add the images

```sh
git lfs install
git clone https://github.com/nguyenanfms/castle5000-image-retrieval.git
cd castle5000-image-retrieval
```

The clone is about 1 GB and already contains every index and the image metadata, so nothing has to be unpacked or rebuilt. GitHub's Download ZIP leaves out the large files.

Copy the 5,000 Castle5000 images directly into `runtime-data/images/` and keep their names, such as `08_1002.jpg`. On Windows (PowerShell):

```powershell
New-Item -ItemType Directory -Force runtime-data\images
Copy-Item "C:\path\to\images\*.jpg" runtime-data\images\
```

On macOS or Linux:

```sh
mkdir -p runtime-data/images
cp /path/to/images/*.jpg runtime-data/images/
```

If you skip the copy, the first start downloads the images (1.4 GB).

### 3. Install dependencies and start the demo

On Windows (PowerShell):

```powershell
powershell -ExecutionPolicy Bypass -File .\start.ps1
```

On macOS or Linux:

```sh
sh start.sh
```

The first start creates `.venv`, installs the requirements, makes the thumbnails, and downloads SigLIP 2 (about 4.3 GB) and Grounding DINO (about 660 MB) into `.cache/huggingface/`. Later starts take a minute or two.

When the terminal prints the URL, open the [search page](http://127.0.0.1:8000/search-v2/), choose **Demo** and sign in with `student` / `student`. The demo uses a mock DRES on port 8090. The [health endpoint](http://127.0.0.1:8000/health) should show `images: 5000` and `region_ready: true`. Press Ctrl+C to stop.

If port 8000 or 8090 is taken, add `--port 8005 --dres-port 8095`. With `--prepare`, the launcher only gets the images ready and exits.

### 4. Add Gemini keys

Image search works without a key; the page then marks **Hiểu câu** and **LLM kiểm** as not configured. Q&A needs a key.

The first start creates `.env` from [`.env.example`](.env.example). Put your [Google AI Studio keys](https://aistudio.google.com/apikey) in it, and restart the app after any change to this file:

```dotenv
QA_ENABLED=true
GEMINI_API_KEYS=["key_1","key_2","key_3"]
```

Search and Q&A share these keys. When a key hits its quota, is overloaded or returns 401, the app moves to the next one, so keys from different Google Cloud projects spread the quota. The optional `SEARCH_PLAN_API_KEY` is tried first for image search. Git ignores `.env`, and the browser never sees the keys.

### 5. Use the competition DRES

Set these values in `.env`. The evaluation ID can stay empty because you pick the Run ID after signing in.

```dotenv
DRES_BASE_URL=https://your-dres-host       # without /api/v2
SESSION_SECRET=any_long_random_string
QA_LOCAL_MODE=false
DRES_DEMO_ENABLED=false                    # optional: hide the Demo choice at sign-in
```

Start without the mock DRES (`sh start.sh --real-dres` on macOS or Linux):

```powershell
powershell -ExecutionPolicy Bypass -File .\start.ps1 --real-dres
```

On the search page, choose **Thi thật**, sign in with the organizers' account and select the Run ID.

### 6. Change the model (optional)

**Cấu hình LLM** in the header sets the model for KIS and QA separately: Gemini, a local Ollama or any OpenAI-compatible server. **Kiểm tra khởi tạo** sends a test request before you save. The choice is stored in `runtime-data/llm-ui-config.json`, never in `.env`.

For Ollama, [install it](https://ollama.com/download), run `ollama pull qwen2.5vl:7b` and reopen the dialog. The dialog looks for Ollama at the URL in `.env`, then `OLLAMA_HOST`, then `127.0.0.1:11434`. It fills in the base URL and lists the installed models, starting with those that read images, which QA needs.

## Ask questions

| Question | Example | What the app does |
| --- | --- | --- |
| About one moment | The laptop question above, or `What are the other people doing while someone opens the refrigerator?` | Finds the frame that shows the moment and answers about that frame: a count, colour, action, or yes or no. A count covers everyone of that kind in the frame, so "tổng" does not mean the whole session. |
| Distinct people in the whole session | `Có bao nhiêu người tham gia buổi thu dữ liệu này?` | Compares people across about 18 frames picked from the metadata to cover the session, without KIS. The count can be off by a few people, so check the tiles marked "nghi trùng" (possible duplicates) under **Xem đối tượng**. |
| Most people at once | `Có tối đa bao nhiêu người cùng xuất hiện trong bếp một lúc?` | Reads the 16 frames that the metadata marks as busiest and answers "at least N". |

Click a person or object under **Xem đối tượng** to open its frame with only that box.

If you have already found the frame, open it and use **Hỏi về ảnh này** to ask about that frame only. This also helps when a loose description makes QA reject the right frame.

In search results, the image viewer has three tabs: **Kiểm chứng** (Gemini's verdict and each condition), **Điều kiện** (matched regions) and **Lân cận** (nearby frames, also with ← →).

## Submit to DRES

In the demo, enter the Run ID for the task:

| Task | Demo Run ID | Submission |
| --- | --- | --- |
| KIS | `00000000-0000-4000-8000-000000005000` | A selected frame. DRES returns its status. |
| QA | `00000000-0000-4000-8000-000000005001` | A short text answer that you review first. The competition graded QA by hand. |

## How it works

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

- Temporal scoring uses capture time, before/after evidence and event boundaries. It is on by default; `SEARCH_TEMPORAL_ENABLED=false` in `.env` turns it off.
- Without a time cue, the search blends Gemini's English caption with the typed query (`SEARCH_ORIGINAL_WEIGHT=0.5`). With one, it scores the target caption and the temporal evidence separately.
- The LLM filter is optional and checks ranks 1 to 4 by default. The page still gives the original ranks of the frames it hides.
- QA sends only the scene part of a question to KIS, as if you had typed it into the search tab, and skips the KIS check because it reads the frames itself.
- QA answers from the first frame that it confirms shows the moment (`QA_SCENE_CHOICE=search_order`). With `best_match`, it compares the frames side by side and picks the one closest to the wording of the description.

The [system diagrams](docs/so-do-he-thong/index.html) (in Vietnamese) show more detail.

## Command-line tools

Run these from the repository directory after the first start. On macOS or Linux, write `.venv/bin/python` instead of `.venv\Scripts\python.exe`.

### Search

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

### Evaluate

Compute P@K, R@K, MAP, MRR, nDCG and Hit@K from the saved run on our 50 KIS queries. This needs no model, key or GPU:

```powershell
.venv\Scripts\python.exe tools/recompute_kis_metrics.py
```

Hit@K is the share of queries with at least one correct frame in the top K:

| Temporal scoring | Hit@10 | Hit@50 | Hit@100 |
| --- | --- | --- | --- |
| Off (`before`) | 26% | 40% | 50% |
| On (`after`) | 28% | 44% | 54% |

Repeat the run without a key, using the query plans that Gemini wrote for it:

```powershell
.venv\Scripts\python.exe -m tools.evaluate_kis_temporal --live-planner --dataset experiments/evaluation/kis_castle5000_50.json --plans-from output/evaluation/kis50-llm-planner-no-verify.json --output output/evaluation/kis50-replay.json
```

Or let Gemini plan the queries again (needs a key):

```powershell
.venv\Scripts\python.exe -m tools.evaluate_kis_temporal --live-planner --dataset experiments/evaluation/kis_castle5000_50.json --output output/evaluation/kis50-new-run.json
```

| Option | Effect |
| --- | --- |
| `--limit 2` | Runs only the first two queries |
| `--resume` | Continues an unfinished report |
| `--verify-images 10` | Lets Gemini check the top frames too |
| `--offline` instead of `--live-planner` | Extracts time cues locally, without a key |

To score the replay instead of the saved rankings, run:

```powershell
.venv\Scripts\python.exe -m tools.recompute_kis_metrics --report output/evaluation/kis50-replay.json
```

Use a complete 50-query run with the top 100 saved on both sides. A partial run or a run with image verification cannot supply these metrics.

For Table 4 and the cosine similarities in the report, run `.venv\Scripts\python.exe -m tools.report_collection` after preparing all 5,000 images. It uses the supplied descriptions and index locally.

### Reproduce competition results (private inputs)

The public 50-query benchmark above is self-contained. The following commands require the original competition files. Keep them outside the checkout. In these examples, `../private/` contains the DRES JSON export, the official score CSV (columns `task,group,team,score` plus any extra columns), and the original workstation search history. Use the virtual environment created by the launcher. No API key is needed.

| Report | Command from the repository root (Windows PowerShell) |
| --- | --- |
| Tables 7, 8 and 12, team scores and penalties | `.venv\Scripts\python.exe -X utf8 -m tools.report_scores --contest ../private/contest.json --scores ../private/scores.csv` |
| Table 9, best rank over six hints per task, plus the time-word check in Section 6.2 | `.venv\Scripts\python.exe -m tools.report_kis --contest ../private/contest.json` |
| Section 5.5, temporal scoring on the 96 official hint variants | `.venv\Scripts\python.exe -m tools.evaluate_kis_temporal --offline --contest ../private/contest.json --output output/evaluation/official-temporal.json` |
| Table 13, replay with stored query plans | `.venv\Scripts\python.exe -m tools.report_kis --contest ../private/contest.json --log ../private/search-history.sqlite3` |

Table 9 ranks all 5,000 frames before event grouping. The temporal comparison uses the grouped list. The replay loads the competition backend from Git commit `dcfab0f` in a temporary directory, so use a full clone. It reads the SQLite log in read-only mode and checks every returned list against the recorded one. The reference run has 46 searches, 20 hits in the top 50 and 26 misses (21 ranked below the top 100 after grouping, 4 replaced by nearby frames, 1 at rank 92 with region checks skipped because the KIS11 plan had no details or conditions). The two `report_kis` runs write `contest-hints.json` and `contest-replay.json` under `output/evaluation/`. Keep these generated reports local.

### Test

The JavaScript tests need Node.js.

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-regions.txt
.venv\Scripts\python.exe -m pytest backend/tests
node backend/tests/test_evidence_overlay.js
node backend/tests/test_qa_side_tabs.js
node backend/tests/test_verify_order.js
```

### Rebuild the indexes

The supplied indexes are ready to use. Rebuild only to repeat feature extraction. Stop the app first and keep the original files until you have checked the new output. These steps assume the same 5,000 images and filenames. If the images change, regenerate region proposals and descriptions for the changed collection too.

#### Whole-image index (local CPU or GPU)

Run after installation. This uses the launcher's model cache and writes to a separate directory. A full CPU run can take hours. Reduce `--batch-size` if memory is limited.

```powershell
.venv\Scripts\python.exe tools/build_index.py --images-dir runtime-data/images --out-dir output/rebuilt --model ViT-SO400M-16-SigLIP2-384 --pretrained webli --batch-size 8
```

Check `output/rebuilt/build_stats.json` for 5,000 indexed images, zero errors and dimension 1,152. Check that the ordered list in `ids.json` matches `runtime-data/ids.json`. To use the rebuild, back up the originals and copy `index.faiss`, `ids.json` and `thumbs/` from `output/rebuilt/` into `runtime-data/`. The app does not require `embeddings.npy`.

#### Region index (Kaggle GPU)

1. Prepare the image input with sibling folders `images/` (5,000 JPGs) and `data/` (a copy of `runtime-data/ids.json` named `ids.json`). Use private inputs only where you have permission. Enable GPU and internet access for the notebooks.
2. For a GPU whole-image build, run [Castle5000_SigLIP_Index.ipynb](notebooks/Castle5000_SigLIP_Index.ipynb) with that input. The SigLIP 2 output is `castle5000_siglip2_index.zip`. The region notebook's evaluation cell needs `siglip2/index.faiss` from that notebook's output or a copy of the supplied global index at this path.
3. Run the command below on the local machine. It converts the 160,000 existing RegionCLIP proposals into the input for the region encoder. It checks the manifest and image order and leaves the notebook unchanged.

```powershell
.venv\Scripts\python.exe tools/make_siglip_region_notebook.py --boxes-only
```

4. Attach `output/kaggle_siglip_region_boxes/region_boxes.json`, the image input and the global index from step 2 to [Castle5000_SigLIP_Regions.ipynb](notebooks/Castle5000_SigLIP_Regions.ipynb). Run all cells. The notebook encodes both tight crops and expanded crops.
5. Extract `castle5000_siglip2_regions.zip` separately. Verify that `regions_sha256` in the new manifest matches the SHA-256 of `runtime-data/regions-siglip2/regions.json`. Keep that JSON file and back up the other files. Copy `regions.npy`, `context.npy`, `manifest.json` and `text_parity.json` into the same folder. Restart the demo and check `/health` for 5,000 images and `region_ready: true`.

The [RegionCLIP proposal notebook](notebooks/Castle5000_RegionCLIP_Build.ipynb) documents the original proposal stage. The older `tools/build_region_index.py` builds a different CLIP index.

## Cost and caching

Measured from `output/qa-api.log` over 246 QA questions and 95 checked searches, including retries and key fallbacks:

| Request | Gemini calls | Time |
| --- | --- | --- |
| QA question | about 15 on average (median 9, 90% of questions at most 26) | median 56 s |
| Distinct people in the whole session | about 20 the first time, then 0 | about 20 to 30 s |
| KIS search | 1 to understand the query + about 2.4 to check the top frames | a few seconds |

| Saved result | Kept in | Cleared by |
| --- | --- | --- |
| Search results | memory, 256 queries | restarting the app |
| Query understanding (KIS) | `output/search-history-plans.sqlite3` | deleting the file |
| Frame checks (KIS) | memory, 64 requests | restarting the app |
| QA answers about one opened image | memory, 128 answers for 10 minutes | waiting 10 minutes or restarting |
| List of distinct people | `runtime-data/qa-people-roster.json` | deleting the file |

Other questions read their frames again each time, so the answer can vary.

The search history in `output/search-history.sqlite3` records each query with its ranked image IDs, about 1 MB per day of heavy use. It keeps everything unless you set `SEARCH_HISTORY_KEEP_DAYS=7` in `.env`, which removes older entries once a day. Searches that you graded in **Nhật ký** always stay, because MRR and Hit@K use them. `output/qa-api.log` rotates at 3 × 2 MB.

## Files

| Path | Contents |
| --- | --- |
| [`frontend/`](frontend/) | Web page, served at `/search-v2/` |
| [`backend/app/`](backend/app/) | FastAPI routes, retrieval, QA and the DRES client |
| [`backend/tests/`](backend/tests/) | Python and JavaScript tests |
| [`runtime-data/`](runtime-data/) | What the app reads: whole-image index (`index.faiss`, `ids.json`), region index (`regions-siglip2/`) and image descriptions (`image-metadata/metadata.jsonl`). `images/` and `thumbs/` are created on your machine. |
| [`runtime/castle5000-media.zip`](runtime/castle5000-media.zip) | The 5,000 images and their thumbnails |
| [`tools/start_local.py`](tools/start_local.py) | Launcher behind `start.ps1` and `start.sh` |
| [`experiments/evaluation/`](experiments/evaluation/) | Evaluation protocol and query sets with accepted frame IDs, including the 50 KIS queries |
| [`output/evaluation/kis50-llm-planner-no-verify.json`](output/evaluation/kis50-llm-planner-no-verify.json) | Saved top 100 for the 50 queries, with temporal scoring off and on |
| [`notebooks/`](notebooks/) | Kaggle and Colab notebooks that build the indexes, and earlier RegionCLIP experiments |

`runtime/castle5000-indexes.zip` and `runtime/open_clip_model.safetensors` belong to an older version with CLIP ViT-B/32 and RegionCLIP. The launcher does not use them, and a clone does not download them.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| An index is missing or only a Git LFS pointer | Run `git lfs install`, then `git lfs pull` in the repository directory. |
| `Could not download the images` or `Missing media for ...` | Copy all 5,000 `.jpg` files directly into `runtime-data/images/` and start again. |
| `ModuleNotFoundError` from a tool or the tests | Use the Python inside `.venv`. |
| `Missing index at data\index.faiss` | Your `.env` is older than [`.env.example`](.env.example). Copy the six `runtime-data/` paths from it. |
| The region index is unavailable | Check the launcher output and the files in `runtime-data/regions-siglip2/`. |
| Gemini returns 429 or 503 | Check the quota or service status, or add keys. You can still search with manual conditions. |
| A Gemini key returns 401 | The key is invalid or revoked. Replace it in `GEMINI_API_KEYS`. |
| `.env` fails to load with a parsing error | `GEMINI_API_KEYS` must be a JSON array on one line with double quotes: `["a","b"]`. |
| An answer looks stale after a code change | Clear the matching entry under [Cost and caching](#cost-and-caching). |

## Credits

The DRES integration builds on [`castle5000_contest`](https://github.com/linh222/castle5000_contest). Image retrieval uses [SigLIP 2 SO400M/16 384](https://huggingface.co/timm/ViT-SO400M-16-SigLIP2-384). See the [third-party notices](THIRD_PARTY_NOTICES) for credits and licenses.
