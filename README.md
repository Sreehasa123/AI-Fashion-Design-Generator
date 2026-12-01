# STYLEGEN AI – Intelligent Fashion Design Generator

An AI-powered, modular fashion design studio built with **Streamlit**, **Python**, **Hugging Face Inference Providers (`FLUX.1-schnell` / `SDXL`)**, **OpenCV**, **Pillow**, and **SQLite**. STYLEGEN AI translates structured apparel specifications and creative designer notes into tailored diffusion prompts and renders original, studio-grade fashion design imagery.

---

## 1. Project Overview

**STYLEGEN AI** bridges fashion domain expertise and generative AI. Rather than requiring users to master complex diffusion prompt syntax, the application provides a guided, garment-aware customization atelier where users choose a collection, garment silhouette, fabric, dual-tone colour palette, occasion, fashion style, sleeve/neck construction, surface pattern, fit, and presentation mode. A dedicated prompt-synthesis engine compiles these validated inputs into a structured couture photography prompt and invokes a real pretrained text-to-image model.

---

## 2. Problem Statement

Fashion designers, boutique labels, students, and apparel entrepreneurs often struggle to rapidly visualize bespoke garment concepts before investing in costly physical sampling. General-purpose AI image generators frequently produce inconsistent clothing geometry, conflicting attributes (e.g., applying sleeve prompts to trousers), or off-style compositions when given unstructured user prompts.

---

## 3. Objectives

- Build an end-to-end, production-structured web application (not a static mockup) with real pretrained text-to-image model integration.
- Enforce dynamic garment-compatibility rules so incompatible options (such as sleeve controls on skirts/trousers or saree drapes on T-shirts) are prevented automatically.
- Synthesize structured, conflict-free fashion prompts with configurable negative prompting where supported by the model.
- Persist every successful design locally as PNG imagery alongside SQLite metadata, enabling searchable Lookbook Gallery browsing and full Generation History auditing.
- Support GPU-free cloud/CPU deployment via Hugging Face Inference Providers while also offering an optional local Diffusers backend.

---

## 4. Key Features

- **5-Page Luxury Atelier UI**: Home Dashboard, Create Fashion Design Studio, Design Gallery, Design History, and About Project.
- **Dynamic Fashion Customization Form**:
  - Collections: *Women*, *Men*, *Unisex* (21 garment types total).
  - Garment-adaptive Sleeve, Neckline, Fit/Silhouette, and Saree-specific styling (*Drape Style* & *Pallu/Border Detail*).
  - Dual Colour Picker + Preset Swatches + Custom Colour Text Input.
  - 10 Textiles, 8 Occasions, 9 Fashion Styles, 10 Patterns, and 6 Presentation Modes.
- **Intelligent Prompt Generation Engine**:
  - Converts validated attributes into detailed couture prompts with fabric texture descriptors and conflict resolution.
  - Interactive prompt preview and fine-tuning before image generation.
- **Real Pretrained AI Integration & Multi-Provider Switching**:
  - Pluggable `BaseImageProvider` architecture supporting **5 interchangeable backends**:
    1. `huggingface` — Hugging Face Inference Providers (`InferenceClient`)
    2. `pollinations` — Pollinations AI (`gen.pollinations.ai`)
    3. `together` — Together AI Images API (`/v1/images/generations`, including `FLUX.1-schnell-Free`)
    4. `fal` — Fal.ai Serverless REST API (`fal.run/fal-ai/flux/schnell`)
    5. `local_diffusers` — Local PyTorch + Diffusers GPU execution
  - Switch providers cleanly via `AI_PROVIDER` in `.env` or live in the Streamlit sidebar.
  - Explicit **HTTP 402 Payment Required / Insufficient Credits** detection (`PaymentRequiredError`) with actionable guidance, alongside `401/403`, `429`, `404/503`, and timeout handling.
  - Never fabricates or substitutes fake/placeholder images when an API call fails.
  - Capability-aware parameter handling (never passes unsupported parameters to distilled models like `FLUX.1-schnell`).
  - Multi-variation generation (1–4 designs) and reproducible fixed-seed support.
- **OpenCV & Pillow Image Pipeline**:
  - Lossless PNG serialization, EXIF-safe RGB normalization, and OpenCV k-means dominant colour palette extraction.
- **SQLite Gallery & Audit History**:
  - Filterable Lookbook Gallery with full-size inspector, PNG download, and two-step confirmed deletion.
  - Complete Generation History tracking design ID, timestamp, selections, prompt, provider, model ID, image path, and status.

---

## 5. Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend** | Streamlit, Custom CSS (`assets/css/style.css`), HTML Components |
| **Backend** | Modular Python 3.10+ (`backend/ai`, `backend/services`, `backend/database`, `backend/utils`) |
| **AI / ML** | Hugging Face `huggingface_hub` (`InferenceClient`), Optional PyTorch & `diffusers` |
| **Image Processing** | Pillow (`PIL`), OpenCV (`opencv-python-headless`), NumPy |
| **Database** | SQLite 3 (local, zero-setup) |
| **Configuration & HTTP** | `python-dotenv`, `requests` |
| **Testing** | `pytest`, Streamlit `AppTest` |

---

## 6. System Architecture

```text
STYLEGEN-AI/
|-- app.py                               # Main Streamlit router & sidebar navigation
|-- config.py                            # Environment variable loader & AppConfig
|-- requirements.txt                     # Python dependencies
|-- .env.example                         # Environment configuration template (no secrets)
|-- .gitignore                           # Excludes .env, .venv, *.db, generated_designs/
|-- .streamlit/config.toml               # Streamlit luxury atelier theme settings
|-- assets/
|   |-- css/style.css                    # Custom typography, hero, cards, swatches
|   |-- images/
|-- frontend/
|   |-- styles.py                        # CSS injector & HTML UI components
|   |-- home.py                          # Home dashboard & quick setup guide
|   |-- fashion_form.py                  # Dynamic garment form, prompt preview & AI studio
|   |-- gallery.py                       # Searchable Lookbook Gallery & delete confirmation
|   |-- history.py                       # Generation audit ledger (success/failed)
|   |-- about.py                         # Architecture, model cards & ethical notes
|-- backend/
|   |-- ai/
|   |   |-- model_config.py              # Model capability registry & validation
|   |   |-- prompt_builder.py            # Natural-language fashion prompt synthesizer
|   |   |-- image_generator.py           # Orchestrator & provider factory
|   |   |-- providers/
|   |       |-- base_provider.py         # Abstract provider & error taxonomy (incl. HTTP 402)
|   |       |-- huggingface_provider.py  # Hugging Face InferenceClient provider
|   |       |-- pollinations_provider.py # Pollinations AI (gen.pollinations.ai) provider
|   |       |-- together_provider.py     # Together AI (/v1/images/generations) provider
|   |       |-- fal_provider.py          # Fal.ai (fal.run) provider
|   |       |-- local_diffusers_provider.py # Optional local PyTorch/Diffusers GPU provider
|   |-- services/
|   |   |-- design_service.py            # End-to-end design creation & history workflow
|   |   |-- image_service.py             # Safe PNG storage, retrieval & deletion
|   |-- database/
|   |   |-- models.py                    # DesignRecord dataclass
|   |   |-- db.py                        # SQLite schema, CRUD & filtering
|   |-- utils/
|       |-- fashion_catalog.py           # Collections, garments, compatibility specs
|       |-- validators.py                # Input validation, safety checks, upload checks
|       |-- image_utils.py               # RGB conversion, PNG bytes, OpenCV colour extraction
|-- generated_designs/                   # Date-organized PNG outputs (git-ignored)
|-- tests/                               # Automated unit, integration & UI smoke tests
```

---

## 7. AI Model Details & Selection Justification

### Primary Default Model: `black-forest-labs/FLUX.1-schnell`
- **Architecture:** 12B-parameter rectified-flow diffusion transformer distilled for 1–4 step inference.
- **License:** **Apache-2.0** (permissive for personal, academic, and commercial portfolios).
- **Why Selected:**
  1. **Superior Textile & Garment Detail:** Captures fine embroidery, silk sheen, denim weave, and crisp silhouettes accurately from multi-attribute prompts.
  2. **Fast Inference:** Requires only 4 steps by default, minimizing latency and API usage.
  3. **No Local GPU Required:** Runs cleanly via Hugging Face Serverless Inference Providers (`router.huggingface.co`) so CPU laptops and Streamlit Community Cloud run smoothly.

### Secondary Supported Model: `stabilityai/stable-diffusion-xl-base-1.0`
- **Architecture:** 3.5B-parameter latent diffusion model.
- **License:** **CreativeML Open RAIL++-M**.
- **When to Use:** Select `stabilityai/stable-diffusion-xl-base-1.0` via `HF_MODEL_ID` (or the studio model selector) when you explicitly want **negative prompt** control and **classifier-free guidance scale** tuning.

> **Important Note on Model Capabilities:** `FLUX.1-schnell` is a distilled model that does not use negative prompts or classifier-free guidance scale. STYLEGEN AI tracks per-model capabilities in `backend/ai/model_config.py` and only exposes and forwards parameters genuinely supported by the active model.

---

## 8. Installation Instructions

### Prerequisites
- Python **3.10+** (tested on Python 3.15)
- Git
- A free Hugging Face account & Access Token (for hosted AI generation)

### Step-by-Step Setup

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/stylegen-ai.git
cd stylegen-ai

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 9. Environment Configuration

Copy `.env.example` to `.env` in the project root:

```bash
# Windows PowerShell
Copy-Item .env.example .env

# macOS / Linux
# cp .env.example .env
```

Edit `.env` and choose your preferred provider (`AI_PROVIDER`):

```ini
# Provider options: huggingface | pollinations | together | fal | local_diffusers
AI_PROVIDER=huggingface

# 1. Hugging Face Inference Providers
HF_TOKEN=hf_your_actual_token_here
HF_MODEL_ID=black-forest-labs/FLUX.1-schnell
HF_INFERENCE_PROVIDER=auto

# 2. Pollinations AI (optional/free key from https://enter.pollinations.ai)
POLLINATIONS_API_KEY=
POLLINATIONS_MODEL_ID=flux

# 3. Together AI (https://api.together.xyz/settings/api-keys)
TOGETHER_API_KEY=
TOGETHER_MODEL_ID=black-forest-labs/FLUX.1-schnell-Free

# 4. Fal.ai (https://fal.ai/dashboard/keys)
FAL_KEY=
FAL_MODEL_ID=fal-ai/flux/schnell

AI_REQUEST_TIMEOUT=120
OUTPUT_DIRECTORY=generated_designs
DATABASE_PATH=data/stylegen.db
```

### Handling HTTP 402 Payment Required on Hugging Face
If your Hugging Face account runs out of monthly included inference credits (`HTTP 402 Payment Required`), STYLEGEN AI will report the credit/payment error clearly without faking an image. You can immediately switch **AI Provider** in the left sidebar (or update `AI_PROVIDER` in `.env`) to `pollinations`, `together`, `fal`, or `local_diffusers`.

### How to Create `HF_TOKEN`
1. Visit [Hugging Face Access Tokens](https://huggingface.co/settings/tokens).
2. Click **Create new token** (Fine-grained or User Access Token).
3. Enable **Make calls to Inference Providers**.
4. Paste the token into `.env` (never commit `.env` to GitHub).

---

## 10. How to Run the Application

```bash
streamlit run app.py
```

Then open the local URL printed in your terminal (typically `http://localhost:8501`).

---

## 11. Screenshots

> Add screenshots of your live running application here after deploying or running locally with your `HF_TOKEN`:
> - `assets/images/home_dashboard.png` – Studio Home Dashboard
> - `assets/images/create_design_studio.png` – Dynamic Garment Customization & Prompt Preview
> - `assets/images/generated_anarkali.png` – Rendered AI Fashion Design & OpenCV Palette
> - `assets/images/design_gallery.png` – Lookbook Gallery & Inspector

---

## 12. Testing Instructions

The test suite uses mocked Hugging Face API responses so all automated tests run offline without consuming API credits:

```bash
pytest -v
```

Covered test modules:
- `tests/test_validators.py`: Attribute validation, garment compatibility, prompt length/safety, upload checks.
- `tests/test_prompt_builder.py`: Prompt synthesis, bottomwear omission, saree details, conflict resolution.
- `tests/test_database.py`: SQLite initialization, CRUD, filtering, and failed-record guardrails.
- `tests/test_image_service.py`: PNG persistence, OpenCV colour extraction, path-traversal protection, deletion.
- `tests/test_ai_providers.py`: Provider/model config validation, HTTP 401/403/429/404/503 error mapping, timeouts, and mocked end-to-end orchestration.
- `tests/test_app_smoke.py`: Streamlit `AppTest` navigation across all 5 pages and dynamic garment switching.

---

## 13. Limitations

- **API Quota & Latency:** Hosted inference depends on Hugging Face Inference Providers availability, rate limits, and monthly free/paid credit quotas.
- **Conceptual Visuals Only:** Generated designs are visual inspiration renders and are **not** production-ready sewing patterns, measurements, or factory tech packs.
- **Local Diffusers Hardware:** Switching `AI_PROVIDER=local_diffusers` requires installing `torch` + `diffusers` and having a CUDA/MPS GPU with 8–24 GB VRAM.

---

## 14. Future Enhancements

- Reference-image / sketch-guided ControlNet or IP-Adapter styling workflows.
- Multi-angle turnaround generation (front, side, back) using consistent character/garment seeds.
- Tech-pack PDF export combining generated design image, colour hex swatches, and fabric specs.
- User collections / moodboard folders inside the Gallery.

---

## 15. Deployment (Streamlit Community Cloud)

Because STYLEGEN AI defaults to **serverless Hugging Face Inference Providers** (`AI_PROVIDER=huggingface`), it requires **no GPU** on the hosting server and deploys directly to **Streamlit Community Cloud**:

1. Push the repository to GitHub (ensure `.env` is NOT committed).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and click **New app**.
3. Select your repository, branch, and main file path `app.py`.
4. Under **Advanced settings → Secrets**, add:
   ```toml
   AI_PROVIDER = "huggingface"
   HF_TOKEN = "hf_your_token_here"
   HF_MODEL_ID = "black-forest-labs/FLUX.1-schnell"
   HF_INFERENCE_PROVIDER = "auto"
   ```
5. Click **Deploy**.
*(Note: Streamlit Community Cloud uses ephemeral disk storage across container restarts; for persistent gallery archives in production, pair with external object storage and managed SQL/Postgres.)*

---

## 16. References & Model Licenses

- **FLUX.1-schnell:** [black-forest-labs/FLUX.1-schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell) — Apache-2.0 License.
- **Stable Diffusion XL Base 1.0:** [stabilityai/stable-diffusion-xl-base-1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) — CreativeML Open RAIL++-M License.
- **Hugging Face Inference Providers:** [huggingface.co/docs/inference-providers](https://huggingface.co/docs/inference-providers)
- **Streamlit Documentation:** [docs.streamlit.io](https://docs.streamlit.io/)
