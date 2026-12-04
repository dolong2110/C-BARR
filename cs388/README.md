# CS388 Natural Language Processing (Fall 2026) — Final Project

All deliverables for the UT Austin CS388 Fall 2026 Final Project (**Main Track: Reasoning Methods**) are self-contained in this directory.

## Canvas Submission Deliverables
- **Written Report (PDF, 8 body pages + 2 reference pages):** `cs388_final_report.pdf` (includes clickable unlisted YouTube presentation link `https://youtu.be/3pUG1nKdYik` on page 1)
- **Code-Only Archive (ZIP, zero datasets/videos/secrets):** `cs388_cbarr_code.zip`

## Contents
| Path | Description |
| :--- | :--- |
| `CS388_Final_Project_Fall2026.pdf` | Official CS388 Fall 2026 final project specification & rubric |
| `cs388_final_report.tex`, `cs388_final_report.pdf` | Final written report source & compiled PDF |
| `cs388_cbarr_code.zip` | Code-only ZIP archive for Canvas submission |
| `cs388_cbarr_overleaf.zip` | Standalone Overleaf source archive |
| `cs388_video_slides.tex`, `.pdf`, `.pptx` | 7-slide 16:9 presentation deck (LaTeX, vector PDF, PowerPoint with embedded speaker notes) |
| `cs388_teleprompter_script.md`, `.tex`, `.pdf`, `.docx` | Timed read-aloud teleprompter script (`5:20–5:40`) |
| `cs388_video_script.md` | Slide-by-slide presentation plan & rubric checklist |
| `plot_cs388_figures.py` | Reproduces `figures/cs388_fig{1,2,3}_*.pdf` from frozen `outputs/` JSONs |
| `figures/cs388_fig{1,2,3}_*.pdf` | Native-width vector PDF figures for the report and slides |
| `neurips_2026.sty`, `references.bib` | Local copies so LaTeX compiles standalone inside `cs388/` |

## Rebuild Commands
```bash
# Regenerate report figures from frozen outputs/
python cs388/plot_cs388_figures.py

# Compile report, slides, and teleprompter PDFs standalone
(cd cs388 && tectonic cs388_final_report.tex)
(cd cs388 && tectonic cs388_video_slides.tex)
(cd cs388 && tectonic cs388_teleprompter_script.tex)
```
