"""Probe configured Gemini with a fixed text prompt; never read or send corpus images."""
import asyncio
import argparse
import io
import json
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))
from app.config import Settings
from app.qa_client import GeminiQAClient
from app.qa_evidence import EvidenceInput


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--synthetic-image', action='store_true', help='Send only a generated red square, never a corpus image.')
    args = parser.parse_args()
    settings = Settings(_env_file=ROOT / '.env')
    if urlsplit(settings.qa_base_url).hostname != 'generativelanguage.googleapis.com':
        raise SystemExit('Probe requires the official Google Gemini endpoint.')
    if not settings.qa_api_key:
        raise SystemExit('Gemini key is not configured.')
    client = GeminiQAClient(settings.qa_api_key, settings.qa_model, settings.qa_base_url)
    started = time.monotonic()
    try:
        if args.synthetic_image:
            from PIL import Image
            buffer = io.BytesIO()
            Image.new('RGB', (128, 128), (255, 0, 0)).save(buffer, format='JPEG')
            out = await asyncio.wait_for(client.answer(
                'What is the main color in this image?', 'en',
                [EvidenceInput(evidence_id='e1', image_id='synthetic-red-square.jpg', image_bytes=buffer.getvalue())],
                time.monotonic()+20,
            ), timeout=21)
            result = {'probe': 'generated_red_square', 'model': settings.qa_model, 'elapsed_ms': round((time.monotonic()-started)*1000), 'context_match': out.context_match, 'answerability': out.answerability, 'answer': out.answer, 'evidence_ids': out.evidence_ids}
            print(json.dumps(result, ensure_ascii=True).replace(settings.qa_api_key, '[REDACTED]'), flush=True)
            return
        # Match the application's REST parameters; this prompt is fixed test data.
        response = await asyncio.wait_for(client._generate({
            'contents': [{'role': 'user', 'parts': [{'text': 'Return only this JSON object: {"ok":true}'}]}],
            'generationConfig': {'temperature': 0.0, 'maxOutputTokens': 2048, 'responseMimeType': 'application/json'},
        }, time.monotonic()+20), timeout=21)
        try:
            body = response.json()
        except ValueError:
            body = {}
        error = body.get('error', {})
        candidates = body.get('candidates', [])
        text_parts = [p.get('text', '') for c in candidates for p in c.get('content', {}).get('parts', []) if not p.get('thought')]
        result = {
            'model': settings.qa_model,
            'elapsed_ms': round((time.monotonic()-started)*1000),
            'http': response.status_code,
            'upstream_status': error.get('status'),
            'upstream_message': str(error.get('message', ''))[:1200],
            'finish_reasons': [c.get('finishReason') for c in candidates],
            'reply': ''.join(text_parts)[:200],
        }
    except Exception as exc:
        # Keep credential-bearing request URLs out of the diagnostic output.
        result = {'model': settings.qa_model, 'elapsed_ms': round((time.monotonic()-started)*1000), 'exception_type': type(exc).__name__}
    finally:
        await client.aclose()
    print(json.dumps(result, ensure_ascii=True).replace(settings.qa_api_key, '[REDACTED]'), flush=True)


if __name__ == '__main__':
    asyncio.run(main())
