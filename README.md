# SmartPDF Q&A Assistant

Ask questions about a PDF and get answers with page citations.

## How it works
1. Extracts text from the PDF page by page using pypdf.
2. Splits it into overlapping 150-word chunks tagged with page numbers.
3. Picks the top 3 chunks by keyword overlap with the question.
4. Sends them to GPT-4o-mini with a context-only prompt that asks for page citations, to reduce hallucinations.

## Tech stack
Python, OpenAI API, pypdf, Pandas, Matplotlib

## Setup
```bash
pip install openai pypdf pandas matplotlib
export OPENAI_API_KEY="your-key"   # PowerShell: $env:OPENAI_API_KEY="your-key"
python smartpdf_qa.py
```

## Limitations and next steps
- Keyword matching can miss answers worded differently from the question.
- Next: embedding-based retrieval.
