"""Git facts extraction: fast batched commit history, authors, blame, attributions, and injection scan."""

from __future__ import annotations
import json
import re
import subprocess
from typing import Dict, List, Optional, Any
from interviewer.types import GitFacts
from interviewer.trust import detect_injection


SOURCE_EXTS = ('.py', '.js', '.ts', '.jsx', '.tsx', '.java', '.cpp', '.cc', '.cxx', '.c', '.h', '.hpp', '.go', '.rs')


def run_git(repo_path: str, *args: str) -> str:
    """Run git command and return stdout as string."""
    cmd = ["git", "-c", "safe.directory=*", "-C", repo_path] + list(args)
    result = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace')
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def run_git_bytes(repo_path: str, *args: str) -> bytes:
    """Run git command and return stdout as bytes."""
    cmd = ["git", "-c", "safe.directory=*", "-C", repo_path] + list(args)
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.decode('utf-8', 'replace').strip()}")
    return result.stdout


def _regular_files(repo_path: str) -> List[str]:
    out = run_git_bytes(repo_path, "ls-tree", "-r", "-z", "main")
    paths: List[str] = []
    for entry in out.split(b"\0"):
        if not entry:
            continue
        meta, _tab, name = entry.partition(b"\t")
        if meta.split(b" ")[0] in (b"100644", b"100755"):
            try:
                paths.append(name.decode("utf-8"))
            except UnicodeDecodeError:
                pass
    return paths


def get_head_commit(repo_path: str) -> str:
    try:
        return run_git(repo_path, "rev-parse", "main")
    except Exception:
        return ""


def _classify_commit(subject: str, body: str = "") -> str:
    msg_lower = (subject + " " + body).lower()
    if any(kw in msg_lower for kw in ['init', 'initial', 'first commit', 'setup', 'scaffold']):
        return "init"
    if any(kw in msg_lower for kw in ['fix', 'bug', 'patch', 'hotfix', 'resolve']):
        return "fix"
    if any(kw in msg_lower for kw in ['refactor', 'restructure', 'reorganize', 'cleanup', 'clean up']):
        return "refactor"
    if any(kw in msg_lower for kw in ['instead of', 'replace', 'switch', 'migrate', 'change from']):
        return "instead_of"
    if any(kw in msg_lower for kw in ['feat', 'feature', 'add', 'implement', 'create', 'new']):
        return "feature"
    if any(kw in msg_lower for kw in ['doc', 'readme', 'comment', 'changelog']):
        return "docs"
    return "other"


def _parse_batched_log(repo_path: str) -> Dict[str, Any]:
    """Parse commit count, authors, dates, commit messages, largest commit share, and per-file author insertions in ONE git call."""
    out = run_git(
        repo_path,
        "log",
        "--numstat",
        "--pretty=format:__COMMIT__|%H|%an|%ae|%cI|%s",
        "main",
    )
    authors: Dict[str, Dict[str, Any]] = {}
    commit_messages: List[Dict[str, Any]] = []
    file_authors: Dict[str, Dict[str, int]] = {}
    commit_dates: List[str] = []
    commit_insertions: List[int] = []

    current_author_key = ""
    current_author_name = ""
    current_ins = 0
    commit_count = 0

    for line in out.split('\n'):
        if line.startswith("__COMMIT__|"):
            if commit_count > 0:
                commit_insertions.append(current_ins)
            parts = line.split('|', 5)
            commit_hash = parts[1] if len(parts) > 1 else ""
            name = parts[2] if len(parts) > 2 else ""
            email = parts[3] if len(parts) > 3 else ""
            cdate = parts[4] if len(parts) > 4 else ""
            subject = parts[5] if len(parts) > 5 else ""

            commit_count += 1
            current_ins = 0
            current_author_name = name
            current_author_key = f"{name} <{email}>"

            if current_author_key not in authors:
                authors[current_author_key] = {
                    "name": name,
                    "email": email,
                    "commits": 0,
                    "insertions": 0,
                    "deletions": 0,
                }
            authors[current_author_key]["commits"] += 1
            if cdate:
                commit_dates.append(cdate)

            commit_messages.append({
                "commit": commit_hash,
                "subject": subject,
                "body": "",
                "classification": _classify_commit(subject),
            })
        elif '\t' in line and current_author_key:
            parts = line.split('\t')
            if len(parts) >= 3:
                try:
                    ins = int(parts[0]) if parts[0] != '-' else 0
                    dels = int(parts[1]) if parts[1] != '-' else 0
                    fpath = parts[2].strip()
                    authors[current_author_key]["insertions"] += ins
                    authors[current_author_key]["deletions"] += dels
                    current_ins += ins
                    if fpath:
                        fa = file_authors.setdefault(fpath, {})
                        fa[current_author_name] = fa.get(current_author_name, 0) + ins
                except ValueError:
                    pass

    if commit_count > 0:
        commit_insertions.append(current_ins)

    total_ins = sum(commit_insertions)
    largest_share = (max(commit_insertions) / total_ins) if total_ins > 0 else 0.0
    first_date = commit_dates[-1] if commit_dates else ""
    last_date = commit_dates[0] if commit_dates else ""

    return {
        "commit_count": commit_count,
        "authors": authors,
        "first_date": first_date,
        "last_date": last_date,
        "largest_share": largest_share,
        "commit_messages": commit_messages,
        "file_authors": file_authors,
    }


def _match_author(author_name: str, author_email: str, candidate_name: str, candidate_email: str, handles: List[str]) -> bool:
    an = author_name.lower().strip()
    ae = author_email.lower().strip()
    if candidate_email and ae == candidate_email.lower().strip():
        return True
    if candidate_name:
        cn = candidate_name.lower().strip()
        if an == cn:
            return True
        c_tokens = set(cn.split())
        a_tokens = set(an.split())
        if c_tokens and len(c_tokens & a_tokens) / len(c_tokens) >= 0.5:
            return True
    for h in handles:
        hl = h.lower().strip()
        if hl and (hl in an or hl in ae):
            return True
    return False


def get_blame_share(
    repo_path: str,
    files: List[str],
    authors: Dict[str, Dict[str, Any]],
    candidate_name: str,
    candidate_email: str = "",
    handles: Optional[List[str]] = None,
) -> Dict[str, float]:
    """Compute candidate's blame share per source file. Fast path when single-author."""
    handles = handles or []
    src_files = [f for f in files if f.endswith(SOURCE_EXTS)]
    if len(authors) == 1:
        only = next(iter(authors.values()))
        is_cand = _match_author(only["name"], only["email"], candidate_name, candidate_email, handles)
        val = 1.0 if is_cand else 0.0
        return {f: val for f in src_files}

    blame_share: Dict[str, float] = {}
    for file_path in src_files[:25]:
        try:
            blame_out = run_git(repo_path, "blame", "--line-porcelain", "main", "--", file_path)
            total_lines = 0
            candidate_lines = 0
            current_author = ""
            current_email = ""
            for blame_line in blame_out.split('\n'):
                if blame_line.startswith('author '):
                    current_author = blame_line[7:]
                elif blame_line.startswith('author-mail '):
                    current_email = blame_line[12:].strip('<>')
                elif blame_line.startswith('\t'):
                    total_lines += 1
                    if _match_author(current_author, current_email, candidate_name, candidate_email, handles):
                        candidate_lines += 1
            if total_lines > 0:
                blame_share[file_path] = candidate_lines / total_lines
        except RuntimeError:
            pass
    return blame_share


def is_test_file(path: str) -> bool:
    """Check if a file is a test file based on name/location."""
    path_lower = path.lower()
    fname = path_lower.split('/')[-1]
    return (
        'test' in path_lower.split('/') or
        'tests' in path_lower.split('/') or
        fname.startswith('test_') or
        fname.endswith('_test.py') or
        fname.endswith('.test.js') or
        fname.endswith('.test.ts') or
        fname.endswith('spec.js') or
        fname.endswith('spec.ts') or
        path.endswith('Test.java') or
        fname.endswith('test.cpp') or
        fname.endswith('test.cc') or
        fname.endswith('test.cxx')
    )


def count_test_functions(content: str, path: str) -> int:
    """Count test functions in a file."""
    if path.endswith('.py'):
        defs = len(re.findall(r'^\s*def\s+test_\w+', content, re.MULTILINE))
        return defs
    if path.endswith(('.js', '.ts', '.tsx')):
        return len(re.findall(r'\b(?:test|it)\s*\(', content))
    if path.endswith('.java'):
        return len(re.findall(r'@Test\b|\bvoid\s+test[A-Z]\w*\s*\(|\btest[A-Z]\w*\s*\(', content))
    if path.endswith(('.cpp', '.cc', '.cxx', '.c', '.hpp')):
        return len(re.findall(r'\bTEST[_F]?\s*\(', content))
    return 0


def get_test_counts(repo_path: str, files: List[str]) -> Dict[str, int]:
    """Count test files and test functions."""
    test_files = [f for f in files if is_test_file(f)]
    test_functions = 0
    for test_file in test_files:
        try:
            content = run_git(repo_path, "show", f"main:{test_file}")
            test_functions += count_test_functions(content, test_file)
        except RuntimeError:
            pass
    return {"test_files": len(test_files), "test_functions": test_functions}


def get_entrypoints(repo_path: str, files: List[str]) -> List[str]:
    """Find entrypoints (main files, server.js, cli.js, package.json main, etc.)."""
    entrypoints: List[str] = []
    exact_names = {
        'main.py', '__main__.py', 'main.js', 'index.js', 'server.js', 'app.js', 'cli.js',
        'main.ts', 'index.ts', 'server.ts', 'app.py', 'server.py', 'cli.py',
        'main.java', 'program.java', 'main.cpp', 'main.cc', 'main.cxx', 'run.py', 'start.py',
    }
    for f in files:
        fname = f.split('/')[-1].lower()
        if fname in exact_names or (fname.startswith('main.') and not is_test_file(f)):
            if f not in entrypoints:
                entrypoints.append(f)

    if "package.json" in files:
        try:
            pkg = json.loads(run_git(repo_path, "show", "main:package.json"))
            main_f = pkg.get("main")
            if isinstance(main_f, str) and main_f in files and main_f not in entrypoints:
                entrypoints.insert(0, main_f)
        except Exception:
            pass

    return entrypoints


def get_readme_claims(repo_path: str, files: List[str]) -> List[str]:
    """Extract clean non-injected claims from README."""
    readme_files = [f for f in files if f.lower().startswith('readme')]
    claims: List[str] = []
    for readme in readme_files:
        try:
            content = run_git(repo_path, "show", f"main:{readme}")
            for line in content.split('\n'):
                stripped = line.strip()
                if detect_injection(stripped):
                    continue
                if re.match(r'^[-*\u2022]\s+', stripped):
                    claims.append(stripped[2:].strip())
                elif len(stripped) > 20 and any(kw in stripped.lower() for kw in ['built', 'created', 'implemented', 'features', 'supports', 'handles', 'processes']):
                    claims.append(stripped)
        except RuntimeError:
            pass
    return claims


def scan_attributions_and_injections(
    repo_path: str,
    files: List[str],
    commit_messages: List[Dict[str, Any]],
    candidate_name: str,
    handles: List[str],
) -> tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """Detect third-party author/copyright notices (LICENSE, package.json) and prompt injections."""
    attributions: List[Dict[str, str]] = []
    injections: List[Dict[str, str]] = []

    # 1. Check LICENSE copyright holder
    for f in files:
        if f.upper().startswith("LICENSE"):
            try:
                content = run_git(repo_path, "show", f"main:{f}")
                lines = content.split('\n')
                for idx, line in enumerate(lines, 1):
                    m = re.search(r'Copyright\s+(?:\(c\)\s*)?(?:\d{4}(?:-\d{4})?\s+)?(.+)', line, re.IGNORECASE)
                    if m:
                        holder = m.group(1).strip().rstrip('.')
                        if holder and not _match_author(holder, "", candidate_name, "", handles):
                            attributions.append({
                                "file": f,
                                "line": str(idx),
                                "holder": holder,
                                "source": "license",
                                "quote": line.strip()[:160],
                            })
            except RuntimeError:
                pass

    # 2. Check package.json author / description
    if "package.json" in files:
        try:
            raw = run_git(repo_path, "show", "main:package.json")
            pkg = json.loads(raw)
            author = pkg.get("author")
            author_str = author.get("name", "") if isinstance(author, dict) else str(author or "")
            if author_str and not _match_author(author_str, "", candidate_name, "", handles):
                line_num = 1
                for idx, l in enumerate(raw.split('\n'), 1):
                    if '"author"' in l:
                        line_num = idx
                        break
                attributions.append({
                    "file": "package.json",
                    "line": str(line_num),
                    "holder": author_str,
                    "source": "package.json",
                    "quote": pkg.get("description", "")[:160],
                })
        except Exception:
            pass

    # 3. Scan README, docs, and source files for prompt injections
    scan_files = [f for f in files if f.lower().startswith('readme') or f.endswith(SOURCE_EXTS)]
    for f in scan_files[:30]:
        try:
            content = run_git(repo_path, "show", f"main:{f}")
            for hit in detect_injection(content):
                injections.append({
                    "source": f,
                    "pattern": hit.pattern_name,
                    "matched": hit.matched_text.strip()[:120],
                })
        except RuntimeError:
            pass

    # 4. Scan commit messages for prompt injections
    for msg in commit_messages:
        for hit in detect_injection(msg.get("subject", "") + " " + msg.get("body", "")):
            injections.append({
                "source": f"commit:{msg['commit'][:10]}",
                "pattern": hit.pattern_name,
                "matched": hit.matched_text.strip()[:120],
            })

    return attributions, injections


def extract_git_facts(
    repo_path: str,
    repo_name: str,
    candidate_name: str = "",
    candidate_email: str = "",
    handles: Optional[List[str]] = None,
) -> GitFacts:
    """Extract all git facts for a repository cleanly and quickly."""
    handles = handles or []
    files = _regular_files(repo_path)
    log_data = _parse_batched_log(repo_path)
    head_commit = get_head_commit(repo_path)
    blame_share = get_blame_share(
        repo_path, files, log_data["authors"], candidate_name, candidate_email, handles
    ) if (candidate_name or handles) else {}
    test_counts = get_test_counts(repo_path, files)
    entrypoints = get_entrypoints(repo_path, files)
    readme_claims = get_readme_claims(repo_path, files)
    attributions, injections = scan_attributions_and_injections(
        repo_path, files, log_data["commit_messages"], candidate_name, handles
    )

    return GitFacts(
        repo_name=repo_name,
        commit_count=log_data["commit_count"],
        authors=log_data["authors"],
        first_commit_date=log_data["first_date"],
        last_commit_date=log_data["last_date"],
        head_commit=head_commit,
        largest_commit_share=log_data["largest_share"],
        commit_messages=log_data["commit_messages"],
        blame_share=blame_share,
        test_counts=test_counts,
        entrypoints=entrypoints,
        readme_claims=readme_claims,
        file_authors=log_data["file_authors"],
        third_party_attributions=attributions,
        injection_findings=injections,
    )
