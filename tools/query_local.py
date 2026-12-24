import asyncio
import os
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('HF_HOME', str(ROOT / '.cache' / 'huggingface'))
os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
import sys
sys.path.insert(0, str(ROOT))
from backend.app.config import Settings
from backend.app.search import SearchEngine

async def main():
    parser = argparse.ArgumentParser(description='Search the Castle5000 image index with an English description.')
    parser.add_argument('query')
    parser.add_argument('--top-k', type=int, default=10)
    args = parser.parse_args()
    engine = SearchEngine(Settings())
    results, elapsed = await engine.search(args.query, args.top_k)
    for item in results:
        print(f"{item['score']:.4f}\t{item['id']}")
    print(f'Search: {elapsed} ms')

if __name__ == '__main__':
    asyncio.run(main())
