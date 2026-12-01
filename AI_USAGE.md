# AI usage

## Tools I used, and for what

I used Copilot in VS Code to help implement the drift calculations, PII guards, and prediction service; I used pytest for the public checks and ran the drift report on the supplied CSV files.

## The PII cases my AI-written regex missed at first, and how I found them

My first national-ID pattern counted only 13 digits in total, so it missed valid 14-digit IDs. The provided redaction test caught it, and I corrected the pattern and checked the date and governorate rules against the specification.

## One sentence on what my service does when the model is down, written for a pharmacist

If the model is unavailable or gives an unusable answer, you still receive a clearly labeled rule-based risk estimate using stock cover, supplier fill rate, and lead time.
