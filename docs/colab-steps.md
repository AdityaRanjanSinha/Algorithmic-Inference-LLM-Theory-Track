# What you need to do on Colab and GitHub (step by step)

Everything below is clicking and copy-paste; no coding. Budget about an hour the first time.

## A. Put the code on GitHub (needed for the submission anyway)
1. Sign in at github.com → top right **+** → **New repository**. Name it e.g. `drafts-on-two-clocks`. Choose **Public** (the rules require public before the deadline; you can keep it Private until you submit). Do not add a README. Click **Create repository**.
2. On the new repo page click **uploading an existing file**. Unzip `dotc-submission.zip` on your computer and drag **the contents** of the folder (README.md, submission.py, dotc/, bench/, tests/, tools/, docs/, results/, colab_run.ipynb, requirements.txt, .gitignore) into the page. Click **Commit changes**.
   (Or tell me and I can create the repository in your GitHub account for you.)

## B. Run it on a Colab T4
1. Go to colab.research.google.com → **File → Upload notebook** → choose `colab_run.ipynb` from the zip.
2. **Runtime → Change runtime type → T4 GPU → Save.** Do this before running any cell.
3. Cell 2 already points at your repository, deletes any old copy first and prints the version (`git log`): check it is the newest commit on GitHub.
4. Run the cells top to bottom (click each cell, press Shift+Enter, wait for it to finish).
5. What "good" looks like:
   - cell 1 prints `Tesla T4`;
   - cell 3 ends with `T4 environment and Qwen2 import verified.`;
   - cell 5 ends with `15 passed`;
   - cell 5b (CUDA graph check) prints `{'decode': True, 'chunk': True}` on its first line and `ALL EXACT` on its last;
   - cell 6 prints lines ending in `exact_fraction 1.000` for every variant and trial, then a table of medians. **If any line shows exact_fraction below 1.000, stop and send me `results/practice_log.txt`.**
6. Cell 10 downloads `results.zip`. Upload its files into your repository's `results/` folder (same "Add file → Upload files" page), commit.
7. Send me the medians table from cell 6, the output of cell 7 (batch probe) and the calibration line. I will help you read them and check the report numbers.

## C. Submit (by the deadline in the event announcement)
1. Repository is public, contains `results/practice.json` from the T4 and your `report.pdf` (written by you, using `docs/report-notes.md`).
2. Copy the full commit SHA: on GitHub, click the commit count ("N commits") near the top of the repo, then the copy icon next to the latest commit.
3. Submit the repository URL and SHA as the announcement describes.

## If something breaks
- "No GPU" or not a T4: Runtime → Change runtime type → T4, then **Runtime → Restart session**, and run from cell 1. Colab sometimes has no T4 free; try again later.
- Out of memory: Runtime → Restart session and rerun from cell 3.
- Any red error you don't understand: copy the last 30 lines and send them to me.
