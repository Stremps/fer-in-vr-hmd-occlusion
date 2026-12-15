fer-vr-hmd-occlusion/
│
├── assets/                               # Static resources for occlusion and injection
│   ├── left_eye.png                      # (Antigo Olho_Esquerdo.png)
│   └── right_eye.png                     # (Antigo Olho_Direito.png)
│
├── datasets/                             # Raw datasets folder (ignored by Git)
│   └── README.md                         # Guide: "How to request, download, and structure RAF-DB & AffectNet+ here"
│
├── processed_datasets/                   # Output folder for generated scenarios
│   └── README.md                         # Guide: "Description of the 4 scenarios: Baseline, HMD, HMD-Eyes, Real HMD-Eyes"
│
├── external/                             # Git submodules for external third-party models
│   ├── POSTER_V2/                        # Original or forked POSTER++ repository
│   └── QCS/                              # Original or forked QCS repository
│
├── results/                              # Auto-generated outputs (metrics, confusion matrices, logs)
│   └── .gitkeep                          
│
├── scripts/                              # Core project scripts (Clean naming, no chronological numbers)
│   ├── generation/                       # Scripts to generate occlusion and eye injections
│   │   ├── generate_rafdb.py             # Full scenario pipeline for RAF-DB (includes landmark failure logging)
│   │   └── generate_affectnet.py         # Full scenario pipeline for AffectNet+ (includes landmark failure logging)
│   │
│   └── evaluation/                       # Evaluation scripts and metrics generation
│       ├── eval_poster_rafdb.py          # Evaluates POSTER++ on RAF-DB
│       ├── eval_poster_affectnet.py      # Evaluates POSTER++ on AffectNet+
│       ├── eval_qcs_rafdb.py             # Evaluates QCS on RAF-DB
│       └── eval_qcs_affectnet.py         # Evaluates QCS on AffectNet+
│
├── .gitignore                            # Ignores /datasets, /processed_datasets, /results, *.pth, venvs/
├── requirements.txt                      # Global dependencies (e.g., mediapipe, opencv, torch, etc.)
├── LICENSE                               # MIT License for your original code
└── README.md                             # Main documentation (Methodology, reproduction steps, BibTeX)