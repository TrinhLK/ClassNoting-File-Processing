"""Reconstruct each source on the meeting clock, then diarize the entire source."""
import os
import tempfile
from urllib.parse import urlparse
import numpy as np
import soundfile as sf


def refine_manifest(engine, chunks, download, language='vi'):
    if not isinstance(chunks, list) or not chunks or len(chunks) > 2400:
        raise ValueError('Expected 1..2400 audio chunks')
    result = []
    with tempfile.TemporaryDirectory() as directory:
        for source in sorted(set(c['source'] for c in chunks)):
            if source not in ('mic', 'tab'):
                raise ValueError('Unsupported source')
            pieces = []
            for i, chunk in enumerate(c for c in chunks if c['source'] == source):
                url = urlparse(chunk['url'])
                if url.scheme != 'https' or url.hostname not in ('storage.googleapis.com', 'firebasestorage.googleapis.com'):
                    raise ValueError('Audio must be a signed Firebase/Google Storage URL')
                offset = float(chunk['start'])
                if not np.isfinite(offset) or not 0 <= offset <= 8 * 3600:
                    raise ValueError('Invalid audio clock')
                path = os.path.join(directory, f'{source}_{i}.wav')
                if not download(chunk['url'], path):
                    raise RuntimeError('Audio chunk download failed')
                audio, rate = sf.read(path, dtype='float32')
                if rate != 16000 or audio.ndim != 1 or len(audio) > 16000 * 65:
                    raise ValueError('Expected bounded mono PCM 16kHz chunk')
                pieces.append((round(offset * rate), audio))
            length = max(start + len(audio) for start, audio in pieces)
            if length > 16000 * 8 * 3600:
                raise ValueError('Meeting exceeds eight hours')
            # Disk-backed array avoids allocating multi-hour audio in RAM here.
            target = os.path.join(directory, f'{source}.wav')
            with sf.SoundFile(target, mode='w', samplerate=16000, channels=1, subtype='PCM_16') as out:
                silence = np.zeros(16000, dtype='float32')
                for _ in range((length + 15999) // 16000): out.write(silence)
                for start, audio in sorted(pieces, key=lambda item: item[0]):
                    out.seek(start); out.write(audio)
            segments = engine.process_audio_to_transcript(target, language=language)
            for seg in segments:
                seg['id'] = f"refined_{source}_{seg['id']}"
                seg['speakerId'] = f"{source}:{seg['speakerId']}"
                seg['speakerSource'] = 'diarization'
                seg['uncertain'] = True  # voice cluster is not a verified display name
                result.append(seg)
    return sorted(result, key=lambda s: s['start'])
