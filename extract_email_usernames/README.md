# Extract Email Usernames

This directory contains `extract_usernames.py`, a script that cleanly identifies email addresses within an unstructured block of text and pulls out just the user/local portion (the part appearing before the `@` symbol).

## How it works

1. **Regular Expressions (Regex)**: The script relies on Python's built-in `re` module. It defines a robust regex pattern that matches standard email addresses: `\b([A-Za-z0-9._%+-]+)@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b`.
2. **Capture Groups**: The parentheses `(...)` around the first chunk (`[A-Za-z0-9._%+-]+`) acts as a "Capture Group". This tells the regex engine that while we want to verify the entire email address format is valid (to avoid falsely matching random `@` symbols), we only actually want to extract and save the characters before the `@`.
3. **Extraction**: `re.findall(pattern, text)` scans the whole text and automatically returns a clean list containing only our target captured groups (the usernames).

## How to run

```bash
uv run python extract_email_usernames/extract_usernames.py
```