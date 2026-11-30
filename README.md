# Castle5000 image retrieval

Search 5,000 kitchen images by describing a scene, or ask a question about what happens in the collection. The search tab ranks candidate frames and shows regions that match the query. The Q&A tab returns an answer with the images it used as evidence.

| Mode | Example | What you get |
| --- | --- | --- |
| Known-item search (KIS) | `A man in a striped sweater opens a refrigerator` | Ranked frames, matching regions, and nearby frames from the same event |
| Question answering (QA) | `What are the other people doing while someone opens the refrigerator?` | An answer, source frames, and marked regions when available |

## How it works

The team uses SigLIP 2 for image retrieval in both KIS and Q&A. The [search history](docs/SEARCH_HISTORY.md) records the query and ranked image IDs for evaluation after the competition.

The whole system on one page. Shared parts appear once: both tabs go through the same text understanding, image search, frame reading and DRES submission.

```mermaid
flowchart LR
    U1["Search tab:<br/>description"] --> G1
    U2["Q&A tab:<br/>question"] --> G1
    G1["Gemini reads the text<br/>(cached)"] -->|"scene description"| S
    G1 -->|"distinct people,<br/>whole session"| R
    D[("Frames, indexes,<br/>metadata")] -.->|"read"| S
    D -.->|"read"| R
    S["Image search on the machine:<br/>SigLIP 2 + metadata + regions"] -->|"ranked frames"| K["KIS results"]
    S -->|"frames in search order"| G2["Gemini looks at the frames<br/>(DINO boxes for counts)"]
    G2 -->|"reorders the top (optional)"| K
    G2 -->|"first confirmed frame"| A["Q&A answer + evidence"]
    R["People roster:<br/>Gemini compares people,<br/>duplicates checked on the machine"] -->|"count"| A
    K -->|"submit a frame"| X["DRES"]
    A -->|"submit a short answer"| X
```

A Q&A question about one moment uses image search exactly as the search tab does, then Gemini reads those frames as evidence; only the whole-session people count takes its own path. The sections below show each path in detail.

### 1 · Image search (KIS)

```mermaid
flowchart LR
    A["Description<br/>VI or EN"] -->|"Gemini, cached"| B["English caption,<br/>details, conditions"]
    B --> C["SigLIP 2 query:<br/>caption + 0.5 × typed words"]
    C -->|"all 5,000 frames"| D["Score + metadata match,<br/>one frame per event"]
    D --> E["Region check<br/>of the details"]
    E --> F["Top 50"]
    F -->|"top 3 + metadata picks"| G["Gemini check<br/>(optional)"]
    G -->|"match ↑ · reject hidden<br/>same moment ≈"| H["Order shown"]
```

Ranking runs on the machine in a few seconds. The Gemini check reads the number of top frames set in the tab (4 by default) and only reorders them: matches move up, rejected frames fold away, and a frame from the same moment as a match shows "≈".

### 2 · Q&A about one moment (count, colour, action, yes or no)

```mermaid
flowchart LR
    Q["Question"] -->|"scene part"| D["Description"]
    Q -->|"asked part"| W["What is asked"]
    D -->|"same as the search tab"| S["1 · Image search"]
    S -->|"frames in search order"| R["Gemini reads frames;<br/>DINO boxes for counts"]
    W --> R
    R -->|"first frame confirmed<br/>as the moment"| A["Answer + evidence frame<br/>+ boxes"]
```

The description only picks the frame; the asked part is answered on it. A count covers everyone of that kind in the frame, not only the described person, and a yes or no question gets yes or no.

### 3 · Distinct people in the whole session

```mermaid
flowchart LR
    M["Image metadata"] -->|"busiest frame +<br/>outfit coverage"| F["About 18 frames"]
    F --> L["Gemini lists people<br/>in the busiest frame"]
    F -->|"each frame vs the busiest"| C["Gemini marks<br/>newcomer candidates"]
    L --> G["Gemini assigns each<br/>candidate: listed or new"]
    C --> G
    G -->|"clothing and gender<br/>checked on the machine"| R["People list<br/>(saved to disk)"]
    R -->|"re-ID + attributes"| O["Count + boxes,<br/>suspected duplicates flagged"]
```

This path does not use image search. The list is saved in `runtime-data/qa-people-roster.json`, so the answer stays the same until that file is deleted; it can still be off by a few people, so check the tiles marked "nghi trùng".

**Most people at once.** Q&A reads the 16 frames the metadata marks as busiest and answers "at least N".

The [system diagrams](docs/so-do-he-thong/index.html) show the same paths in more detail (in Vietnamese).

## Run locally

Install 64-bit Python 3.13, Git, and Git LFS. Allow about 20 GB of free disk space for the extracted data, model weights, and Python environment. CPU inference is supported. The first run needs internet access to install dependencies and fetch model weights.

### 1. Clone and fetch the data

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

The two archives total about 2.1 GB. In the Git LFS listing, an asterisk next to each of these two files means it is available locally.

### 2. Start the app

**Windows (PowerShell)**

```powershell
powershell -ExecutionPolicy Bypass -File .\start.ps1
```

**macOS or Linux**

```sh
sh start.sh
```

The launcher creates `.venv` and `.env` if needed, installs dependencies, and extracts the data into `runtime-data/`. The first run also downloads SigLIP 2 (about 4.3 GB) and Grounding DINO (about 660 MB) into `.cache/huggingface/`.

Wait for the terminal to print the app URL. Open the [search page](http://127.0.0.1:8000/search-v2/), select **Demo**, and sign in with `student` as both the username and password. The [health endpoint](http://127.0.0.1:8000/health) should show `images: 5000` and `region_ready: true`. Press Ctrl+C in the terminal to stop the app.

### 3. Enable Gemini for Q&A and image verification

Set these values in `.env` and restart the app. You can use the same [Google AI Studio key](https://aistudio.google.com/apikey) for both fields.

```dotenv
QA_ENABLED=true
QA_API_KEY=your_gemini_api_key
SEARCH_PLAN_API_KEY=your_gemini_api_key
```

The [environment template](.env.example) lists the model settings and options for search, detection, and Q&A. Keep API keys in your local `.env`. Extra keys (`QA_API_KEY_BACKUP`, `QA_API_KEY_BACKUP1` to `QA_API_KEY_BACKUP9`, `SEARCH_PLAN_API_KEY_BACKUP`) spread calls over several projects; the app moves to the next key when one hits a quota or returns 401.

To run on another machine, copy the key lines from your `.env` into the new machine's `.env`. The app never shows keys in the browser.

### 4. Choose the model (optional)

**Cấu hình LLM** in the header sets the provider and model for KIS and QA separately: Gemini API, a local Ollama, or any OpenAI-compatible server. **Kiểm tra khởi tạo** sends one test request before you save. The choice is stored in `runtime-data/llm-ui-config.json`, never in `.env`.

Ollama is found on its own: the dialog checks the URL in `.env`, then `OLLAMA_HOST`, then `127.0.0.1:11434`, lists the installed models (models that read images first, which QA needs) and fills in the model and base URL when you pick Ollama. To use it, install [Ollama](https://ollama.com/download), run `ollama pull qwen2.5vl:7b`, and reopen the dialog.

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

Repeated requests reuse earlier results, which is why a question asked before returns almost at once:

| Cache | Kept in | Cleared by |
| --- | --- | --- |
| Search results | memory, 256 queries | restarting the app |
| Query understanding (KIS) | `output/search-history-plans.sqlite3` | deleting the file |
| Frame checks (KIS) | memory, 64 requests | restarting the app |
| QA answers | memory, 128 answers for 10 minutes | waiting 10 minutes or restarting |
| Whole-session roster | `runtime-data/qa-people-roster.json` | deleting the file |

To time a question again, change a word or clear the matching cache.

The search history (`output/search-history.sqlite3`, about 1 MB a day of heavy use) keeps everything by default. Set `SEARCH_HISTORY_KEEP_DAYS=7` in `.env` to keep only the last 7 days; old entries are removed once a day, except searches you graded in **Nhật ký** (they feed MRR and Hit@K). `output/qa-api.log` already rotates at 3 × 2 MB.

Search uses both the planner's English sentence and the words you typed (`SEARCH_ORIGINAL_WEIGHT=0.5`), so a slightly different wording moves the results less. Gemini's check of the top frames always includes the search's own top 3.

When you have already found the frame in the search tab, open it and use **Hỏi về ảnh này**: QA then answers about that frame only. A free QA question reads frames in the search tab's order and answers from the first one it confirms shows the moment (`QA_SCENE_CHOICE=search_order`, the default). `best_match` instead compares the frames side by side and picks the one closest to the description word for word. When the description is loose, the reader can still reject the frame you know is right.

## Submit answers to DRES

The launcher starts a mock DRES server on port 8090 by default. Use the demo Run ID for the task you want to try.

| Task | Demo Run ID | Submission |
| --- | --- | --- |
| KIS | `00000000-0000-4000-8000-000000005000` | Submit a selected frame. DRES returns its status. |
| QA | `00000000-0000-4000-8000-000000005001` | Review and submit a short text answer. The competition uses manual grading for QA. |

For a real DRES instance, set `DRES_BASE_URL`, `DRES_EVALUATION_ID`, and `SESSION_SECRET` in `.env`. Add `--real-dres` to the startup command and sign in with the account supplied by the organizers.

## Data and code

| Path | What it contains |
| --- | --- |
| [`frontend/`](frontend/) | The one web UI (served at `/search-v2/`): search, Q&A, evidence inspection and submission |
| [`backend/app/`](backend/app/) | FastAPI routes, retrieval, QA, and the DRES client |
| [`runtime/castle5000-media.zip`](runtime/castle5000-media.zip) | 5,000 images and their thumbnails |
| [`runtime/castle5000-siglip2.zip`](runtime/castle5000-siglip2.zip) | Whole-image FAISS index, SigLIP 2 region index, and precomputed image descriptions |
| [`tools/start_local.py`](tools/start_local.py) | Local startup and archive extraction. Pass `--prepare` to extract the data without starting the app. |
| [`tools/package_release.py`](tools/package_release.py) | Rebuilds runtime archives from prepared data |

The legacy release uses CLIP ViT-B/32 and RegionCLIP. The launcher uses it when the SigLIP 2 archive is unavailable and the legacy archives and weights are present.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| A ZIP is missing or only contains a Git LFS pointer | Repeat the selective `git lfs pull` from the repository directory. |
| Port 8000 or 8090 is already in use | Add `--port 8005 --dres-port 8095` to the launcher command and open the URL printed in the terminal. |
| The region index is unavailable | Check the launcher output and confirm both archives downloaded and extracted. |
| Gemini returns 429 or 503 | Check quota or service availability, or add backup keys. You can keep searching with manual conditions while Gemini is unavailable. |
| A Gemini key returns 401 | The key is invalid or revoked. Replace it in `.env`; the app already skips to the next key. |
| An answer looks stale after a code change | Clear the cache that holds it (see Cost and caching). |

## Credits

The DRES integration builds on [`castle5000_contest`](https://github.com/linh222/castle5000_contest). The current release uses [SigLIP 2 SO400M/16 384](https://huggingface.co/timm/ViT-SO400M-16-SigLIP2-384). See [third-party notices](THIRD_PARTY_NOTICES) for model credits and license terms.
