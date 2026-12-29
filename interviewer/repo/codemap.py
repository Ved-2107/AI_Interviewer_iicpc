"""Code map: file tree, exact line counts, symbols, tests, entrypoints."""

from __future__ import annotations
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Any
from interviewer.types import CodeMap
from interviewer.repo.gitfacts import get_entrypoints, is_test_file, _regular_files


def run_git(repo_path: str, *args: str) -> str:
    cmd = ["git", "-c", "safe.directory=*", "-C", repo_path] + list(args)
    result = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace')
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def run_git_bytes(repo_path: str, *args: str) -> bytes:
    cmd = ["git", "-c", "safe.directory=*", "-C", repo_path] + list(args)
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.decode('utf-8', 'replace').strip()}")
    return result.stdout


def _blob_line_count(raw_bytes: bytes) -> int:
    """Count lines exactly as harness/reference.py does."""
    lines = raw_bytes.split(b"\n")
    if lines and lines[-1] == b"":
        lines.pop()
    return len(lines)


def _is_doc_file(path: str) -> bool:
    lower = path.lower()
    fname = lower.split('/')[-1]
    return (
        fname.startswith("readme") or
        fname.startswith("license") or
        lower.startswith("docs/") or
        lower.endswith(".md")
    )


def get_file_tree(files: List[str]) -> Dict[str, Any]:
    """Get file tree as nested dict."""
    tree: Dict[str, Any] = {}
    for f in files:
        parts = f.split('/')
        node = tree
        for part in parts[:-1]:
            if part not in node:
                node[part] = {}
            node = node[part]
        node[parts[-1]] = {"type": "file", "path": f}
    return tree


def extract_python_symbols(content: str, file_path: str, max_line: int) -> List[Dict[str, Any]]:
    """Extract symbols from Python file using AST."""
    symbols = []
    try:
        import ast
        tree = ast.parse(content)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                s = max(1, node.lineno)
                e = max(s, min(node.end_lineno or s, max_line))
                symbols.append({
                    "type": "function",
                    "name": node.name,
                    "file": file_path,
                    "start_line": s,
                    "end_line": e,
                    "docstring": ast.get_docstring(node) or "",
                })
            elif isinstance(node, ast.ClassDef):
                s = max(1, node.lineno)
                e = max(s, min(node.end_lineno or s, max_line))
                symbols.append({
                    "type": "class",
                    "name": node.name,
                    "file": file_path,
                    "start_line": s,
                    "end_line": e,
                    "docstring": ast.get_docstring(node) or "",
                })
    except Exception:
        pass
    return symbols


def extract_js_symbols(content: str, file_path: str, max_line: int) -> List[Dict[str, Any]]:
    """Extract symbols from JS/TS file using regex."""
    symbols = []
    for match in re.finditer(r'(?:export\s+)?(?:async\s+)?function\s+(\w+)\s*\(', content):
        s = content[:match.start()].count('\n') + 1
        symbols.append({
            "type": "function",
            "name": match.group(1),
            "file": file_path,
            "start_line": s,
            "end_line": min(max_line, s + 15),
            "docstring": "",
        })
    for match in re.finditer(r'(?:export\s+)?(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s+)?\([^)]*\)\s*=>', content):
        s = content[:match.start()].count('\n') + 1
        symbols.append({
            "type": "function",
            "name": match.group(1),
            "file": file_path,
            "start_line": s,
            "end_line": min(max_line, s + 15),
            "docstring": "",
        })
    for match in re.finditer(r'(?:export\s+)?class\s+(\w+)', content):
        s = content[:match.start()].count('\n') + 1
        symbols.append({
            "type": "class",
            "name": match.group(1),
            "file": file_path,
            "start_line": s,
            "end_line": min(max_line, s + 25),
            "docstring": "",
        })
    return symbols


def extract_java_symbols(content: str, file_path: str, max_line: int) -> List[Dict[str, Any]]:
    """Extract symbols from Java file using regex."""
    symbols = []
    for match in re.finditer(r'(?:public|private|protected)?\s*(?:static\s+)?(?:\w+\s+)+(\w+)\s*\([^)]*\)\s*\{', content):
        s = content[:match.start()].count('\n') + 1
        symbols.append({
            "type": "method",
            "name": match.group(1),
            "file": file_path,
            "start_line": s,
            "end_line": min(max_line, s + 15),
            "docstring": "",
        })
    for match in re.finditer(r'(?:public\s+)?(?:class|enum|interface)\s+(\w+)', content):
        s = content[:match.start()].count('\n') + 1
        symbols.append({
            "type": "class",
            "name": match.group(1),
            "file": file_path,
            "start_line": s,
            "end_line": min(max_line, s + 25),
            "docstring": "",
        })
    return symbols


def extract_cpp_symbols(content: str, file_path: str, max_line: int) -> List[Dict[str, Any]]:
    """Extract symbols from C++ file using regex."""
    symbols = []
    for match in re.finditer(r'(?:\w+\s+)+(\w+)\s*\([^)]*\)\s*(?:const\s*)?\{', content):
        name = match.group(1)
        if name not in ('if', 'for', 'while', 'switch', 'catch', 'return', 'new', 'delete'):
            s = content[:match.start()].count('\n') + 1
            symbols.append({
                "type": "function",
                "name": name,
                "file": file_path,
                "start_line": s,
                "end_line": min(max_line, s + 15),
                "docstring": "",
            })
    for match in re.finditer(r'(?:class|struct)\s+(\w+)', content):
        s = content[:match.start()].count('\n') + 1
        symbols.append({
            "type": "class",
            "name": match.group(1),
            "file": file_path,
            "start_line": s,
            "end_line": min(max_line, s + 25),
            "docstring": "",
        })
    return symbols


def _extract_symbols_from_content(content: str, file_path: str, max_line: int) -> List[Dict[str, Any]]:
    if max_line <= 0:
        return []
    ext = Path(file_path).suffix.lower()
    if ext == '.py':
        return extract_python_symbols(content, file_path, max_line)
    if ext in ('.js', '.ts', '.jsx', '.tsx'):
        return extract_js_symbols(content, file_path, max_line)
    if ext == '.java':
        return extract_java_symbols(content, file_path, max_line)
    if ext in ('.cpp', '.cc', '.cxx', '.c', '.h', '.hpp'):
        return extract_cpp_symbols(content, file_path, max_line)
    return []


def chunk_file(content: str, file_path: str, max_line: int, max_lines: int = 40) -> List[Dict[str, Any]]:
    """Chunk file into overlapping windows with exact harness-compatible line bounds."""
    if max_line <= 0:
        return []
    lines = content.split('\n')
    if len(lines) > max_line:
        lines = lines[:max_line]
    is_doc = _is_doc_file(file_path)
    chunks = []

    if len(lines) <= max_lines:
        chunks.append({
            "file": file_path,
            "start_line": 1,
            "end_line": max_line,
            "content": content,
            "is_doc": is_doc,
        })
    else:
        step = max_lines // 2
        for i in range(0, len(lines), step):
            end = min(i + max_lines, max_line)
            chunk_content = '\n'.join(lines[i:end])
            chunks.append({
                "file": file_path,
                "start_line": i + 1,
                "end_line": end,
                "content": chunk_content,
                "is_doc": is_doc,
            })
            if end == max_line:
                break
    return chunks


def build_code_map(repo_path: str, repo_name: str) -> CodeMap:
    """Build complete code map for a repository using one cat-file pass per file."""
    files = _regular_files(repo_path)
    file_tree = get_file_tree(files)
    test_files = [f for f in files if is_test_file(f)]
    entrypoints = get_entrypoints(repo_path, files)

    all_symbols: Dict[str, List[Dict[str, Any]]] = {}
    chunks: List[Dict[str, Any]] = []
    file_line_counts: Dict[str, int] = {}

    for f in files:
        try:
            raw_bytes = run_git_bytes(repo_path, "cat-file", "blob", f"main:{f}")
        except RuntimeError:
            continue
        lc = _blob_line_count(raw_bytes)
        file_line_counts[f] = lc
        if lc == 0:
            continue
        content = raw_bytes.decode("utf-8", errors="replace")
        symbols = _extract_symbols_from_content(content, f, lc)
        if symbols:
            all_symbols[f] = symbols
        if content.strip():
            chunks.extend(chunk_file(content, f, lc))

    return CodeMap(
        repo_name=repo_name,
        file_tree=file_tree,
        symbols=all_symbols,
        test_files=test_files,
        entrypoints=entrypoints,
        chunks=chunks,
        file_paths=files,
        file_line_counts=file_line_counts,
    )
