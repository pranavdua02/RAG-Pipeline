import os
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass

# Primary: camelot (lattice then stream), Fallback: pdfplumber
try:
	import camelot
	_HAS_CAMELOT = True
except Exception:
	_HAS_CAMELOT = False

try:
	import pdfplumber
	_HAS_PDFPLUMBER = True
except Exception:
	_HAS_PDFPLUMBER = False

@dataclass
class TableResult:
	page: int
	table_index: int
	markdown: str
	csv: str
	meta: Dict[str, Any]
	description: str


def _to_markdown(df) -> str:
	if df is None or df.empty:
		return ""
	# Build markdown with header
	headers = list(map(str, df.columns))
	lines = []
	lines.append("| " + " | ".join(headers) + " |")
	lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
	for _, row in df.iterrows():
		cells = [str(x) if x is not None else "" for x in row.tolist()]
		lines.append("| " + " | ".join(cells) + " |")
	return "\n".join(lines)


def _to_description(df, caption: Optional[str]) -> str:
	if df is None or df.empty:
		return ""
	rows, cols = df.shape
	desc = []
	if caption:
		desc.append(f"Table titled: {caption}")
	else:
		desc.append(f"Table with {rows} rows and {cols} columns")
	if cols:
		desc.append("Columns: " + ", ".join(map(str, df.columns)))
	if rows > 0:
		first_row = df.iloc[0].tolist()
		desc.append("Sample: " + ", ".join(map(lambda x: str(x)[:40], first_row)))
	return ". ".join(desc) + "."


def _merge_multi_page(dfs: List[Tuple[int, Any]]) -> List[Tuple[List[int], Any]]:
	"""Merge consecutive pages when headers align."""
	if not dfs:
		return []
	merged: List[Tuple[List[int], Any]] = []
	current_pages = [dfs[0][0]]
	current_df = dfs[0][1]
	for (page, df) in dfs[1:]:
		if list(df.columns) == list(current_df.columns):
			# append rows
			current_df = current_df._append(df, ignore_index=True)
			current_pages.append(page)
		else:
			merged.append((current_pages, current_df))
			current_pages = [page]
			current_df = df
	merged.append((current_pages, current_df))
	return merged


def extract_tables(pdf_path: str, conservative: bool = True) -> List[TableResult]:
	"""
	Extract tables from a digital PDF using Camelot first (lattice -> stream),
	falling back to pdfplumber. Returns each table as a single chunk.
	"""
	results: List[TableResult] = []

	# Collect (page, df) pairs
	dfs: List[Tuple[int, Any]] = []

	if _HAS_CAMELOT:
		try:
			# lattice (for ruled tables)
			lattice = camelot.read_pdf(pdf_path, flavor="lattice", pages="all")
			for t in lattice:
				if t.df is not None and t.df.shape[0] >= 3 and t.df.shape[1] >= 2:
					dfs.append((t.page-1, t.df))
			# stream (for whitespace-delimited tables)
			stream = camelot.read_pdf(pdf_path, flavor="stream", pages="all")
			for t in stream:
				if t.df is not None and t.df.shape[0] >= 3 and t.df.shape[1] >= 2:
					dfs.append((t.page-1, t.df))
		except Exception:
			pass

	if not dfs and _HAS_PDFPLUMBER:
		try:
			import pandas as pd
			with pdfplumber.open(pdf_path) as pdf:
				for pi, page in enumerate(pdf.pages):
					try:
						tables = page.extract_tables() or []
						for tbl in tables:
							if not tbl or len(tbl) < 3 or len(tbl[0]) < 2:
								continue
							df = pd.DataFrame(tbl[1:], columns=tbl[0])
							dfs.append((pi, df))
					except Exception:
						continue
		except Exception:
			pass

	if not dfs:
		return results

	# Sort by page then merge multi-page tables by header alignment
	dfs.sort(key=lambda x: x[0])
	merged = _merge_multi_page(dfs)

	# Build single-chunk results
	for group_idx, (pages, df) in enumerate(merged):
		caption = None  # could be inferred from nearby text later
		markdown = _to_markdown(df)
		csv = df.to_csv(index=False)
		meta = {
			"is_table": True,
			"page_range": [min(pages)+1, max(pages)+1],
			"rows": int(df.shape[0]),
			"columns": int(df.shape[1]),
			"table_id": f"t{group_idx}",
		}
		description = _to_description(df, caption)
		results.append(TableResult(page=min(pages)+1, table_index=group_idx, markdown=markdown, csv=csv, meta=meta, description=description))

	return results
