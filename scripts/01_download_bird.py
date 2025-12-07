#!/usr/bin/env python3
"""Download BIRD dataset from HuggingFace.

BIRD Dataset Structure:
- dev.json: 1,534 development examples
- train.json: 9,428 training examples
- dev_databases/: 11 SQLite databases for dev set
- train_databases/: 84 SQLite databases for training

Key databases for banking domain:
- financial: Financial transactions database
- debit_card_specializing: Debit card transactions
"""

import os
import sys
import json
import zipfile
import shutil
from pathlib import Path

import requests
from tqdm import tqdm
from rich.console import Console
from rich.panel import Panel

console = Console()

# BIRD dataset download URLs
BIRD_DEV_URL = "https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip"
BIRD_TRAIN_URL = "https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip"

# Alternative: Use smaller dev set only for initial testing
DOWNLOAD_TRAIN = False  # Set True to also download training data (~1.5GB)


def download_file(url: str, dest_path: Path, desc: str = "Downloading") -> None:
    """Download a file with progress bar."""
    response = requests.get(url, stream=True)
    response.raise_for_status()

    total_size = int(response.headers.get("content-length", 0))

    with open(dest_path, "wb") as f:
        with tqdm(total=total_size, unit="B", unit_scale=True, desc=desc) as pbar:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                pbar.update(len(chunk))


def extract_zip(zip_path: Path, extract_to: Path) -> None:
    """Extract a zip file."""
    console.print(f"[yellow]Extracting {zip_path.name}...[/yellow]")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_to)
    console.print(f"[green]Extracted to {extract_to}[/green]")


def main() -> None:
    """Download and setup BIRD dataset."""
    # Get project root (parent of scripts/)
    project_root = Path(__file__).parent.parent
    data_dir = project_root / "data" / "bird"
    data_dir.mkdir(parents=True, exist_ok=True)

    console.print(Panel.fit(
        "[bold blue]BIRD Dataset Downloader[/bold blue]\n"
        "This will download the BIRD benchmark dataset.",
        title="Setup"
    ))

    # Download dev set (required)
    dev_zip = data_dir / "dev.zip"
    if not dev_zip.exists():
        console.print("\n[bold]Downloading BIRD dev set (~500MB)...[/bold]")
        download_file(BIRD_DEV_URL, dev_zip, "Dev set")
    else:
        console.print("[dim]Dev set already downloaded[/dim]")

    # Extract dev set
    dev_json = data_dir / "dev" / "dev.json"
    if not dev_json.exists():
        extract_zip(dev_zip, data_dir)
        # Move contents if nested
        nested_dev = data_dir / "dev_20240627"
        if nested_dev.exists():
            for item in nested_dev.iterdir():
                shutil.move(str(item), str(data_dir / "dev" / item.name))
            nested_dev.rmdir()

    # Download train set (optional, large)
    if DOWNLOAD_TRAIN:
        train_zip = data_dir / "train.zip"
        if not train_zip.exists():
            console.print("\n[bold]Downloading BIRD train set (~1.5GB)...[/bold]")
            download_file(BIRD_TRAIN_URL, train_zip, "Train set")
        else:
            console.print("[dim]Train set already downloaded[/dim]")

        train_json = data_dir / "train" / "train.json"
        if not train_json.exists():
            extract_zip(train_zip, data_dir)

    # Verify installation
    console.print("\n[bold]Verifying installation...[/bold]")

    # Check dev.json
    dev_json_paths = list(data_dir.rglob("dev.json"))
    if dev_json_paths:
        dev_json_path = dev_json_paths[0]
        with open(dev_json_path) as f:
            dev_data = json.load(f)
        console.print(f"[green]✓ Found dev.json with {len(dev_data)} examples[/green]")

        # Show sample
        sample = dev_data[0]
        console.print(f"\n[dim]Sample entry:[/dim]")
        console.print(f"  Question: {sample.get('question', 'N/A')[:80]}...")
        console.print(f"  DB: {sample.get('db_id', 'N/A')}")
        console.print(f"  Difficulty: {sample.get('difficulty', 'N/A')}")
    else:
        console.print("[red]✗ dev.json not found[/red]")
        sys.exit(1)

    # Check databases
    db_dirs = list(data_dir.rglob("*_databases"))
    if db_dirs:
        db_dir = db_dirs[0]
        databases = [d for d in db_dir.iterdir() if d.is_dir()]
        console.print(f"[green]✓ Found {len(databases)} databases[/green]")

        # List banking-related databases
        banking_dbs = [d.name for d in databases if "financ" in d.name.lower() or "debit" in d.name.lower() or "bank" in d.name.lower()]
        if banking_dbs:
            console.print(f"[cyan]  Banking-related: {', '.join(banking_dbs)}[/cyan]")
    else:
        console.print("[yellow]⚠ No database directories found[/yellow]")

    console.print(Panel.fit(
        "[bold green]Setup complete![/bold green]\n"
        f"Data location: {data_dir}",
        title="Done"
    ))


if __name__ == "__main__":
    main()
