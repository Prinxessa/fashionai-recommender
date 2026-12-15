"""Local photo-to-catalogue search using frozen FashionCLIP image features.

Index a small, authorized image folder, then serve a localhost-only upload UI.
The image folder, derived embeddings and real-data results stay outside Git.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit


CHECKPOINT = 'patrickjohncyh/fashion-clip'
IMAGE_TYPES = {'.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.png': 'image/png', '.webp': 'image/webp'}
ID_PATTERN = re.compile(r'^[A-Za-z0-9_-]{1,80}$')
MAX_UPLOAD = 8 * 1024 * 1024
MAX_PIXELS = 25_000_000


def catalogue(folder):
    """Use each filename stem as its article ID; reject ambiguous or unsafe IDs."""
    if not folder.is_dir():
        raise ValueError(f'Image directory does not exist: {folder}')
    found = {}
    for path in sorted(folder.rglob('*')):
        if not path.is_file() or path.suffix.lower() not in IMAGE_TYPES:
            continue
        ident = path.stem
        if not ID_PATTERN.fullmatch(ident):
            raise ValueError(f'Invalid image filename (article ID): {path.name}')
        if ident in found:
            raise ValueError(f'Duplicate article ID {ident}; keep one image per article.')
        found[ident] = path
    if not found:
        raise ValueError(f'No JPG, PNG or WebP images in {folder}')
    return found


def manifest(images):
    records = []
    for ident, path in sorted(images.items()):
        stat = path.stat()
        records.append((ident, str(path.resolve()), stat.st_size, stat.st_mtime_ns))
    return hashlib.sha256(json.dumps(records).encode()).hexdigest()


def names_from_csv(path):
    if path is None:
        return {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'article_id', 'prod_name'}.issubset(reader.fieldnames or []):
            raise ValueError('Articles CSV needs article_id and prod_name columns.')
        return {row['article_id']: row['prod_name'] for row in reader}


class ImageEncoder:
    def __init__(self, device):
        try:
            import torch
            from PIL import Image
            from transformers import CLIPImageProcessorPil, CLIPModel
        except ImportError as exc:
            raise RuntimeError('Install pillow, numpy, torch and transformers in .venv first.') from exc
        if device == 'mps' and not torch.backends.mps.is_available():
            raise ValueError('MPS is unavailable; use --device cpu.')
        self.torch = torch
        self.Image = Image
        self.Image.MAX_IMAGE_PIXELS = MAX_PIXELS
        self.device = device
        # Match the checkpoint's published preprocessor_config.json. Instantiating
        # directly also works when the earlier text-only run cached model weights
        # but never downloaded the image preprocessor configuration.
        self.processor = CLIPImageProcessorPil(
            do_resize=True, size=224, resample=3, do_center_crop=True,
            crop_size=224, do_normalize=True,
            image_mean=[0.48145466, 0.4578275, 0.40821073],
            image_std=[0.26862954, 0.26130258, 0.27577711])
        self.model = CLIPModel.from_pretrained(CHECKPOINT, trust_remote_code=False,
                                               use_safetensors=True).to(device).eval()

    def encode(self, images):
        """Accept PIL images; return unit-length vectors in original order."""
        with self.torch.inference_mode():
            inputs = self.processor(images=images, return_tensors='pt')
            output = self.model.get_image_features(
                **{key: value.to(self.device) for key, value in inputs.items()})
            if isinstance(output, self.torch.Tensor):
                features = output
            elif getattr(output, 'image_embeds', None) is not None:
                features = output.image_embeds
            elif getattr(output, 'pooler_output', None) is not None:
                pooled = output.pooler_output
                features = (pooled if pooled.shape[-1] == self.model.config.projection_dim
                            else self.model.visual_projection(pooled))
            else:
                raise ValueError('Unexpected FashionCLIP image-feature output.')
            return self.torch.nn.functional.normalize(features.float(), dim=-1).cpu().numpy()

    def open_image(self, source):
        try:
            with self.Image.open(source) as image:
                if image.width * image.height > MAX_PIXELS:
                    raise ValueError('Image dimensions are too large.')
                return image.convert('RGB')
        except (self.Image.UnidentifiedImageError, OSError, self.Image.DecompressionBombError) as exc:
            raise ValueError('Upload a valid JPG, PNG or WebP image.') from exc


def save_index(images, encoder, cache, batch_size):
    import numpy as np
    ids = sorted(images)
    vectors = []
    for offset in range(0, len(ids), batch_size):
        batch = [encoder.open_image(images[ident]) for ident in ids[offset:offset + batch_size]]
        vectors.append(encoder.encode(batch))
        print(f'Indexed {min(offset + batch_size, len(ids)):,}/{len(ids):,} images', flush=True)
    meta = {'model': CHECKPOINT, 'manifest': manifest(images), 'count': len(ids)}
    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_name(cache.name + '.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, ids=np.asarray(ids), vectors=np.concatenate(vectors),
                            metadata=np.asarray(json.dumps(meta)))
    os.replace(temporary, cache)
    return meta


def load_index(images, cache):
    import numpy as np
    with np.load(cache, allow_pickle=False) as stored:
        ids = stored['ids'].tolist()
        vectors = stored['vectors'].astype('float32')
        meta = json.loads(stored['metadata'].item())
    if (meta.get('model') != CHECKPOINT or meta.get('manifest') != manifest(images)
            or ids != sorted(images) or vectors.ndim != 2
            or vectors.shape[0] != len(ids) or not np.isfinite(vectors).all()):
        raise ValueError('Image folder changed or index is invalid; run index again.')
    return ids, vectors


def rank(ids, vectors, query, limit=12):
    """Return similarity-ranked article IDs, breaking ties by ID."""
    import numpy as np
    query = np.asarray(query).reshape(-1)
    if vectors.ndim != 2 or vectors.shape[1] != len(query):
        raise ValueError('Query vector does not match the image index.')
    scores = vectors @ query
    return [(ids[i], float(scores[i])) for i in sorted(range(len(ids)),
            key=lambda i: (-float(scores[i]), ids[i]))[:limit]]


PAGE = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FashionAI · Visual search</title><style>
:root{font:17px system-ui;color:#203b32;background:#f5f3ed}*{box-sizing:border-box}body{margin:0}
main{max-width:1100px;margin:auto;padding:40px 24px 80px}h1{font-size:clamp(2.7rem,7vw,5rem);line-height:1.05;margin:12px 0}
p{line-height:1.6}.intro{max-width:800px}.notice{background:#f8e8bc;padding:18px 22px;border-radius:16px;margin:24px 0}
form{background:white;padding:24px;border:1px solid #d6dfd8;border-radius:20px;display:grid;gap:15px}
input{font:inherit;max-width:100%}button{font:inherit;border:0;border-radius:10px;background:#204f3d;color:white;padding:13px 22px;cursor:pointer;justify-self:start}
button:disabled{opacity:.6;cursor:wait}button:focus-visible,input:focus-visible{outline:3px solid #308468;outline-offset:3px}
.preview{max-width:220px;max-height:220px;object-fit:contain}.cards{padding:0;list-style:none;display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:18px}
.card{background:white;border:1px solid #d8dfd8;border-radius:18px;overflow:hidden}.card img{width:100%;height:225px;object-fit:contain;background:#ecebe5}
.card div{padding:14px}.card strong{display:block;overflow-wrap:anywhere}.card small{color:#50665c}footer{font-size:.85rem;margin-top:32px}
</style><main><small>FASHIONAI / LOCAL VISUAL SEARCH PROTOTYPE</small><h1>Find the look.</h1>
<p class="intro">Upload a garment photo to find visually similar pictures in this local catalogue.</p>
<div class="notice">Research prototype. Results show image similarity, not outfit compatibility, current stock, purchase likelihood or a verified exact match. The uploaded image is processed on this computer.</div>
<form id="search"><label for="photo">Choose a garment photo (JPG, PNG or WebP; up to 8 MB)</label><input id="photo" type="file" accept="image/jpeg,image/png,image/webp" required>
<img id="preview" class="preview" alt="Selected photo preview" hidden><button id="button">Find similar items</button></form>
<h2>Visual matches</h2><p id="status" role="status" aria-live="polite">Choose an image to begin.</p><ol id="results" class="cards"></ol>
<footer>Images are loaded from your local catalogue. Article names, when present, come from your local CSV. No images or customer histories are included in the public Git repository.</footer>
<script>
const photo=document.getElementById('photo'), preview=document.getElementById('preview');let previewUrl;
photo.addEventListener('change',()=>{if(previewUrl) URL.revokeObjectURL(previewUrl);const file=photo.files[0];
 preview.hidden=!file;if(file){previewUrl=URL.createObjectURL(file);preview.src=previewUrl;}});
document.getElementById('search').addEventListener('submit',async event=>{event.preventDefault();const file=photo.files[0];if(!file)return;
 const status=document.getElementById('status'),button=document.getElementById('button'),list=document.getElementById('results');
 list.replaceChildren();button.disabled=true;status.textContent='Searching the local catalogue…';
 try{const response=await fetch('/search',{method:'POST',headers:{'Content-Type':file.type||'application/octet-stream'},body:file});
 const payload=await response.json();if(!response.ok)throw Error(payload.error||'Search failed');
 status.textContent=payload.results.length+' visually similar articles found.';
 for(const item of payload.results){const li=document.createElement('li');li.className='card';
 const img=document.createElement('img');img.src='/image/'+encodeURIComponent(item.id);img.alt='Catalogue photo of '+item.name;
 const details=document.createElement('div'),name=document.createElement('strong'),id=document.createElement('small');
 name.textContent=item.name;id.textContent='Article ID: '+item.id;details.append(name,id);li.append(img,details);list.append(li);}
 }catch(error){status.textContent=error.message;}finally{button.disabled=false;}});
</script></main></html>'''


def make_server(images, cache, names, device, port, encoder=None):
    ids, vectors = load_index(images, cache)
    encoder = encoder or ImageEncoder(device)
    class Handler(BaseHTTPRequestHandler):
        def send_bytes(self, status, payload, content_type):
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(payload)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Security-Policy', "default-src 'self'; img-src 'self' blob:; script-src 'unsafe-inline' 'self'; style-src 'unsafe-inline' 'self'; connect-src 'self'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(payload)

        def send_json(self, status, payload):
            self.send_bytes(status, json.dumps(payload).encode(), 'application/json; charset=utf-8')

        def do_GET(self):
            route = urlsplit(self.path).path
            if route == '/':
                self.send_bytes(200, PAGE.encode(), 'text/html; charset=utf-8')
            elif route.startswith('/image/'):
                ident = unquote(route[len('/image/'):])
                path = images.get(ident) if ID_PATTERN.fullmatch(ident) else None
                if path is None:
                    self.send_json(404, {'error': 'Image not found.'})
                else:
                    self.send_bytes(200, path.read_bytes(), IMAGE_TYPES[path.suffix.lower()])
            else:
                self.send_json(404, {'error': 'Page not found.'})

        def do_POST(self):
            if urlsplit(self.path).path != '/search':
                self.send_json(404, {'error': 'Page not found.'}); return
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= MAX_UPLOAD:
                    raise ValueError('Photo must be under 8 MB.')
                if self.headers.get('Content-Type', '').split(';')[0] not in IMAGE_TYPES.values():
                    raise ValueError('Upload a JPG, PNG or WebP image.')
                image = encoder.open_image(io.BytesIO(self.rfile.read(size)))
                matches = rank(ids, vectors, encoder.encode([image])[0])
                self.send_json(200, {'results': [{'id': ident, 'name': names.get(ident) or ident}
                                                 for ident, _ in matches]})
            except (ValueError, OSError) as exc:
                self.send_json(400, {'error': str(exc)})

    return ThreadingHTTPServer(('127.0.0.1', port), Handler)


def serve(images, cache, names, device, port):
    server = make_server(images, cache, names, device, port)
    print(f'Visual search: http://127.0.0.1:{server.server_port}/', flush=True)
    print('Press Ctrl+C in the terminal to stop.', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('index', 'serve'))
    parser.add_argument('--images', type=Path, required=True, help='Local JPG/PNG/WebP folder; filenames are article IDs')
    parser.add_argument('--articles', type=Path, help='Optional local articles.csv for article names')
    parser.add_argument('--cache', type=Path, default=Path('reports/visual_search/embeddings.npz'))
    parser.add_argument('--device', choices=('mps', 'cpu'), default='cpu')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    if args.batch_size < 1 or not 1 <= args.port <= 65535:
        parser.error('batch-size must be positive and port must be 1–65535')
    try:
        images = catalogue(args.images)
        if args.step == 'index':
            save_index(images, ImageEncoder(args.device), args.cache, args.batch_size)
            print('Index saved:', args.cache.resolve())
        else:
            serve(images, args.cache, names_from_csv(args.articles), args.device, args.port)
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        parser.exit(2, f'FashionAI visual search: {exc}\n')


if __name__ == '__main__':
    main()
