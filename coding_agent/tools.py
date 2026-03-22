"""Coding agent tools implementation."""

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Dict, Any, List

from loguru import logger

WORKSPACE = Path("/workspaces/free-claude-code")


def list_files(path: str, recursive: bool = False) -> str:
    """List files in directory."""
    p = WORKSPACE / path.lstrip("/")
    if not p.exists():
        return f"Error: Path not found: {p}"
    if p.is_file():
        return str(p)
    try:
        if recursive:
            items = [str(f.relative_to(WORKSPACE)) for f in p.rglob("*")]
        else:
            items = [f.name for f in p.iterdir()]
        return "\n".join(items) or "Empty"
    except PermissionError:
        return "Permission denied"


def read_file(path: str) -> str:
    """Read file content."""
    p = WORKSPACE / path.lstrip("/")
    if not p.exists():
        return f"Error: File not found: {p}"
    try:
        return p.read_text(encoding="utf-8")
    except Exception as e:
        return f"Error reading file: {e}"


def create_file(path: str, content: str) -> str:
    """Create or overwrite file with content."""
    p = WORKSPACE / path.lstrip("/")
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"Created {p}"
    except Exception as e:
        return f"Error creating file: {e}"


def edit_file(path: str, old_str: str, new_str: str) -> str:
    """Exact string replace in file."""
    p = WORKSPACE / path.lstrip("/")
    if not p.exists():
        return f"Error: File not found: {p}"
    try:
        text = p.read_text(encoding="utf-8")
        if old_str not in text:
            return f"Error: '{old_str}' not found in {p}"
        new_text = text.replace(old_str, new_str, 1)  # First occurrence
        p.write_text(new_text, encoding="utf-8")
        return f"Edited {p}: replaced '{old_str[:50]}...' with '{new_str[:50]}...'"
    except Exception as e:
        return f"Error editing file: {e}"


def search_files(path: str, regex: str, file_pattern: str = "*.py") -> str:
    """Regex search in files."""
    p = WORKSPACE / path.lstrip("/")
    if not p.exists():
        return "Path not found"
    matches = []
    try:
        for f in p.rglob(file_pattern):
            if f.is_file():
                content = f.read_text(errors="ignore")
                for m in re.finditer(regex, content):
                    ctx = content[max(0, m.start()-50):m.end()+50]
                    matches.append(f"{f}: {ctx}")
        return "\n".join(matches[:20]) or "No matches"
    except Exception as e:
        return f"Error: {e}"


def execute_command(command: str) -> str:
    """Execute shell command in workspace."""
    try:
        logger.info(f"Executing: {command}")
        result = subprocess.run(command, shell=True, cwd=str(WORKSPACE), capture_output=True, text=True, timeout=30)
        out = result.stdout or ""
        err = result.stderr or ""
        if result.returncode != 0:
            return f"Exit {result.returncode}:\n{err}\n{out}"
        return out or "Success (no output)"
    except subprocess.TimeoutExpired:
        return "Timeout (30s)"
    except Exception as e:
        return f"Error: {e}"


TOOL_IMPL = {
    "list_files": list_files,
    "read_file": read_file,
    "create_file": create_file,
    "edit_file": edit_file,
    "search_files": search_files,
    "execute_command": execute_command,
}


def call_tool(tool_name: str, args: Dict[str, Any]) -> str:
    """Dispatch tool call."""
    impl = TOOL_IMPL.get(tool_name)
    if not impl:
        return f"Unknown tool: {tool_name}"
    try:
        return impl(**args)
    except Exception as e:
        return f"Tool error: {e}"

