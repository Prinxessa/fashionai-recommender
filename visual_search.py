"""Local photo-to-catalogue search using frozen FashionCLIP image features.

Index a small, authorized image folder, then serve a localhost-only upload UI.
The image folder, derived embeddings and real-data results stay outside Git.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from brand_catalogue import read_brand_catalogue
from catalogue_feedback import export_review_csv, record_gap, record_review, summarize_gaps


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


def pad_square(image):
    """Keep the complete image visible on a 224px white square."""
    from PIL import Image, ImageOps
    fitted = ImageOps.contain(image, (224, 224), method=Image.Resampling.LANCZOS)
    canvas = Image.new('RGB', (224, 224), (255, 255, 255))
    canvas.paste(fitted, ((224 - fitted.width) // 2, (224 - fitted.height) // 2))
    return canvas


def prepare_image(image, preprocess):
    if preprocess == 'square-pad':
        return pad_square(image)
    if preprocess == 'full':
        return image
    raise ValueError(f'Unknown image preprocessing: {preprocess}')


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


def save_index(images, encoder, cache, batch_size, preprocess='full'):
    import numpy as np
    ids = sorted(images)
    vectors = []
    for offset in range(0, len(ids), batch_size):
        batch = [prepare_image(encoder.open_image(images[ident]), preprocess)
                 for ident in ids[offset:offset + batch_size]]
        vectors.append(encoder.encode(batch))
        print(f'Indexed {min(offset + batch_size, len(ids)):,}/{len(ids):,} images', flush=True)
    meta = {'model': CHECKPOINT, 'manifest': manifest(images), 'count': len(ids),
            'preprocess': preprocess}
    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_name(cache.name + '.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, ids=np.asarray(ids), vectors=np.concatenate(vectors),
                            metadata=np.asarray(json.dumps(meta)))
    os.replace(temporary, cache)
    return meta


def load_index(images, cache, preprocess='full'):
    import numpy as np
    with np.load(cache, allow_pickle=False) as stored:
        ids = stored['ids'].tolist()
        vectors = stored['vectors'].astype('float32')
        meta = json.loads(stored['metadata'].item())
    if (meta.get('model') != CHECKPOINT or meta.get('manifest') != manifest(images)
            or meta.get('preprocess', 'full') != preprocess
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


def load_selective_policy(path, cache, gallery_count):
    """Bind a locally fitted gap rule to the exact index used by the demo."""
    if gallery_count < 2:
        raise ValueError('Selective search requires at least two catalogue images.')
    policy = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(policy, dict):
        raise ValueError('Selective policy must be a JSON object.')
    cutoff = policy.get('cutoff')
    if (isinstance(cutoff, bool) or not isinstance(cutoff, (int, float))
            or not math.isfinite(cutoff) or not -1 <= cutoff <= 1):
        raise ValueError('Selective policy has an invalid cutoff.')
    digest = hashlib.sha256(cache.read_bytes()).hexdigest()
    if policy.get('index_sha256') != digest:
        raise ValueError('Selective policy was fitted to a different image index.')
    if not isinstance(policy.get('development_sha256'), str) or not re.fullmatch(
            r'[0-9a-f]{64}', policy['development_sha256']):
        raise ValueError('Selective policy needs a development report fingerprint.')
    return float(cutoff)


def crop_image(image, coordinates):
    """Crop a selected normalized rectangle; reject tiny or invalid selections."""
    try:
        box = json.loads(coordinates)
        if (not isinstance(box, list) or len(box) != 4
                or any(isinstance(value, bool) or not isinstance(value, (int, float))
                       or not math.isfinite(value) for value in box)):
            raise ValueError
        left, top, right, bottom = box
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1
                and right - left >= 0.05 and bottom - top >= 0.05):
            raise ValueError
    except (ValueError, TypeError):
        raise ValueError('Select a valid area at least 5% of the photo width and height.') from None
    bounds = (int(left * image.width), int(top * image.height),
              math.ceil(right * image.width), math.ceil(bottom * image.height))
    return image.crop(bounds)


PAGE = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FashionAI · Visual search</title><style>
:root{font:17px system-ui;color:#203b32;background:#f5f3ed}*{box-sizing:border-box}body{margin:0}
main{max-width:1100px;margin:auto;padding:40px 24px 80px}h1{font-size:clamp(2.7rem,7vw,5rem);line-height:1.05;margin:12px 0}
p{line-height:1.6}.intro{max-width:800px}.notice{background:#f8e8bc;padding:18px 22px;border-radius:16px;margin:24px 0}
form{background:white;padding:24px;border:1px solid #d6dfd8;border-radius:20px;display:grid;gap:15px}
input,select{font:inherit;max-width:100%}select{padding:10px}button{font:inherit;border:0;border-radius:10px;background:#204f3d;color:white;padding:13px 22px;cursor:pointer;justify-self:start}
button:disabled{opacity:.6;cursor:wait}button:focus-visible,input:focus-visible{outline:3px solid #308468;outline-offset:3px}
#preview{max-width:100%;max-height:360px;width:auto;height:auto;touch-action:none;cursor:crosshair;background:#eee}
#clear{background:#667c70}.hint{margin:0;color:#50665c}.cards{padding:0;list-style:none;display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:18px}
.card{background:white;border:1px solid #d8dfd8;border-radius:18px;overflow:hidden}.card img{width:100%;height:225px;object-fit:contain;background:#ecebe5}
.card div{padding:14px}.card strong{display:block;overflow-wrap:anywhere}.card small{color:#50665c}footer{font-size:.85rem;margin-top:32px}
</style><main><small>FASHIONAI / LOCAL VISUAL SEARCH PROTOTYPE</small><h1>Find the look.</h1>
<p class="intro">Upload a product photo to search pictures in this local catalogue.</p>
<div class="notice">__SEARCH_NOTICE__ Results do not verify an exact product, stock or outfit compatibility. The uploaded image is processed on this computer.</div>
<form id="search"><label for="photo">Choose a product photo (JPG, PNG or WebP; up to 8 MB)</label><input id="photo" type="file" accept="image/jpeg,image/png,image/webp" required>
<label id="category-label" for="category" hidden>Search within a category</label><select id="category" hidden><option value="">All available categories</option></select>
<p class="hint">For an outfit photo, drag a box around the item you want to find. Leave it unselected to search the whole photo.</p>
<canvas id="preview" role="img" aria-label="Selected photo; drag to select an item" hidden></canvas>
<button id="clear" type="button" hidden>Clear selection</button><button id="button">Find similar items</button></form>
<h2>Closest catalogue images</h2><p id="status" role="status" aria-live="polite">Choose an image to begin.</p><ol id="results" class="cards"></ol>
__FEEDBACK_UI__
<footer>Images are loaded from your local catalogue. Article names, when present, come from your local CSV. No images or customer histories are included in the public Git repository.</footer>
<script>
const photo=document.getElementById('photo'),preview=document.getElementById('preview'),ctx=preview.getContext('2d');
const clear=document.getElementById('clear'),category=document.getElementById('category');let previewUrl,source,selection,start;
fetch('/categories').then(response=>response.ok?response.json():null).then(payload=>{
 if(!payload)return;for(const value of payload.categories){const option=document.createElement('option');option.value=value;option.textContent=value;category.append(option);}
 category.hidden=false;document.getElementById('category-label').hidden=false;
}).catch(()=>{});
function redraw(){if(!source)return;ctx.drawImage(source,0,0,preview.width,preview.height);
 if(selection){const [x1,y1,x2,y2]=selection;ctx.strokeStyle='#d94545';ctx.lineWidth=Math.max(3,preview.width/180);
 ctx.strokeRect(x1*preview.width,y1*preview.height,(x2-x1)*preview.width,(y2-y1)*preview.height);}}
function position(event){const rect=preview.getBoundingClientRect();return [Math.max(0,Math.min(1,(event.clientX-rect.left)/rect.width)),
 Math.max(0,Math.min(1,(event.clientY-rect.top)/rect.height))];}
photo.addEventListener('change',()=>{if(previewUrl) URL.revokeObjectURL(previewUrl);source=null;selection=null;start=null;
 clear.hidden=true;preview.hidden=true;const file=photo.files[0];if(!file)return;
 previewUrl=URL.createObjectURL(file);const image=new Image();image.onload=()=>{if(photo.files[0]!==file)return;
 source=image;preview.width=image.naturalWidth;preview.height=image.naturalHeight;preview.hidden=false;redraw();};image.src=previewUrl;});
preview.addEventListener('pointerdown',event=>{if(!source)return;start=position(event);preview.setPointerCapture(event.pointerId);});
preview.addEventListener('pointermove',event=>{if(!start)return;const end=position(event);
 selection=[Math.min(start[0],end[0]),Math.min(start[1],end[1]),Math.max(start[0],end[0]),Math.max(start[1],end[1])];redraw();});
preview.addEventListener('pointerup',event=>{if(!start)return;const end=position(event);
 selection=[Math.min(start[0],end[0]),Math.min(start[1],end[1]),Math.max(start[0],end[0]),Math.max(start[1],end[1])];
 start=null;if(selection[2]-selection[0]<.05||selection[3]-selection[1]<.05)selection=null;
 clear.hidden=!selection;redraw();});
clear.addEventListener('click',()=>{selection=null;clear.hidden=true;redraw();});
document.getElementById('search').addEventListener('submit',async event=>{event.preventDefault();const file=photo.files[0];if(!file)return;
 const status=document.getElementById('status'),button=document.getElementById('button'),list=document.getElementById('results');
 list.replaceChildren();button.disabled=true;status.textContent='Searching the local catalogue…';
 try{const headers={'Content-Type':file.type||'application/octet-stream'};
 if(selection)headers['X-Crop-Box']=JSON.stringify(selection);
 const target=category.value?'/search?'+new URLSearchParams({category:category.value}):'/search';
 const response=await fetch(target,{method:'POST',headers,body:file});
 const payload=await response.json();if(!response.ok)throw Error(payload.error||'Search failed');
 if(payload.decision==='no_clear_match'){
   status.textContent='No clear match in this catalogue. Try another product photo or select a tighter area. This is an experimental rule, not a guarantee that the item is absent.';
   return;
 }
 status.textContent=payload.results.length+' nearest images in this catalogue, ranked using '+(payload.mode==='selected'?'the selected area.':'the whole photo.')+' Check each result visually.';
 for(const item of payload.results){const li=document.createElement('li');li.className='card';
 const img=document.createElement('img');img.src='/image/'+encodeURIComponent(item.id);img.alt='Catalogue photo of '+item.name;
 const details=document.createElement('div'),name=document.createElement('strong'),id=document.createElement('small');
 name.textContent=item.name;id.textContent='Article ID: '+item.id;details.append(name,id);
 if(item.category){const meta=document.createElement('small');meta.textContent=item.category+' · '+item.variant+' · '+item.price+' '+item.currency;details.append(meta);}
 li.append(img,details);list.append(li);}
 }catch(error){status.textContent=error.message;}finally{button.disabled=false;}});
</script></main></html>'''

FEEDBACK_UI = '''<section class="notice"><h2>Couldn't find what you wanted?</h2>
<p>Tell this local brand demo what was missing. This is your feedback, not an automatic finding. Do not include personal information; your uploaded photo is not saved.</p>
<form id="gap-form"><label for="gap-category">Category</label><select id="gap-category" required></select>
<label for="gap-description">Describe the missing item</label><input id="gap-description" maxlength="120" minlength="3" required placeholder="e.g. red wide-leg trousers">
<button>Submit feedback</button><p id="gap-status" role="status" aria-live="polite"></p></form>
<p><a href="/insights">View local merchant feedback summary</a></p></section>
<script>fetch('/categories').then(r=>r.json()).then(data=>{
 const select=document.getElementById('gap-category');for(const value of data.categories){
 const option=document.createElement('option');option.value=value;option.textContent=value;select.append(option);}
 const other=document.createElement('option');other.value='Other / not carried';other.textContent=other.value;select.append(other);});
document.getElementById('gap-form').addEventListener('submit',async event=>{
 event.preventDefault();const form=event.currentTarget,button=form.querySelector('button'),status=document.getElementById('gap-status');
 button.disabled=true;try{const response=await fetch('/feedback',{method:'POST',headers:{'Content-Type':'application/json'},
 body:JSON.stringify({category:document.getElementById('gap-category').value,description:document.getElementById('gap-description').value})});
 const result=await response.json();if(!response.ok)throw Error(result.error||'Could not save feedback.');
 status.textContent='Thanks. Your request was recorded on this computer.';form.reset();
 }catch(error){status.textContent=error.message;}finally{button.disabled=false;}});</script>'''

INSIGHTS_PAGE = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FashionAI · Catalogue review</title><style>body{font:18px system-ui;max-width:900px;margin:3rem auto;padding:0 1rem;color:#203b32;background:#f5f3ed}li{padding:1rem;margin:.7rem 0;background:white;border-radius:.5rem}a{color:#204f3d}label{display:block;margin:.6rem 0}input,select,button{font:inherit;padding:.35rem}button{background:#204f3d;color:white;border:0;border-radius:.3rem;cursor:pointer}</style>
<h1>Review catalogue requests</h1><p>Explicit shopper feedback from this computer. Counts are not verified demand, purchases, or proof that an item is absent. A possible gap is a manual assessment, not a sales forecast.</p>
<p id="count">Loading…</p><p id="review-counts"></p><p><a href="/insights.csv" download="catalogue_review.csv">Download private review CSV</a></p><ol id="requests"></ol><a href="/">Back to search</a>
<script>async function refresh(){try{const response=await fetch('/insights.json'),data=await response.json();
 document.getElementById('count').textContent=data.total+' submitted request(s) · '+data.requests.length+' distinct description(s)';
 const counts=data.reviewed_groups;document.getElementById('review-counts').textContent=counts.needs_review+' to review · '+counts.catalogue_match+' covered · '+counts.possible_gap+' possible gap(s). Counts are distinct descriptions, not shoppers.';
 const list=document.getElementById('requests');list.replaceChildren();for(const item of data.requests){const li=document.createElement('li');
 const title=document.createElement('strong');title.textContent=item.category+' · '+item.description+' · '+item.count+' request(s)';
 const form=document.createElement('form'),label=document.createElement('label'),select=document.createElement('select');
 label.textContent='Manual review: ';for(const [value,text] of [['needs_review','Needs review'],['catalogue_match','Covered by available item'],['possible_gap','Possible assortment gap']]){
 const option=document.createElement('option');option.value=value;option.textContent=text;select.append(option);}
 select.value=item.review.status;label.append(select);
 const articleLabel=document.createElement('label'),input=document.createElement('input');articleLabel.textContent='Available article ID (when covered): ';
 input.maxLength=80;input.value=item.review.article_id;articleLabel.append(input);
 const showArticle=()=>{articleLabel.hidden=select.value!=='catalogue_match';if(articleLabel.hidden)input.value='';};
 select.addEventListener('change',showArticle);showArticle();
 const button=document.createElement('button'),status=document.createElement('p');button.textContent='Save review';status.setAttribute('role','status');
 if(item.review.stale)status.textContent='Previously linked item is unavailable in this snapshot. Review again.';
 form.append(label,articleLabel,button,status);form.addEventListener('submit',async event=>{event.preventDefault();button.disabled=true;
 try{const res=await fetch('/review',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({id:item.id,status:select.value,article_id:input.value.trim()})});
 const result=await res.json();if(!res.ok)throw Error(result.error||'Could not save review.');await refresh();}
 catch(error){status.textContent=error.message;}finally{button.disabled=false;}});li.append(title,form);list.append(li);}
 }catch(error){document.getElementById('count').textContent='Could not load feedback.';}}refresh();</script></html>'''


def make_server(images, cache, names, device, port, encoder=None, preprocess='full', policy=None,
                brand_catalogue=None, feedback_log=None):
    ids, vectors = load_index(images, cache, preprocess)
    if brand_catalogue is not None and policy is not None:
        raise ValueError('A selective policy needs fresh evaluation on the available-only gallery.')
    if feedback_log is not None and brand_catalogue is None:
        raise ValueError('Feedback requires a brand catalogue.')
    products = read_brand_catalogue(brand_catalogue, set(ids)) if brand_catalogue else None
    if products is not None:
        active = [index for index, ident in enumerate(ids) if products[ident]['available_qty'] > 0]
        search_ids = [ids[index] for index in active]
        search_vectors = vectors[active]
        active_ids = set(search_ids)
        categories = sorted({products[ident]['category'] for ident in search_ids})
    else:
        search_ids, search_vectors = ids, vectors
        active_ids = set(ids)
    cutoff = load_selective_policy(policy, cache, len(ids)) if policy is not None else None
    notice = ('Research prototype. Experimental selective mode may withhold results when '
              'the first two similarity scores are too close. It was developed on catalogue '
              'shoe views and has not been validated on shopper photos or other catalogues.'
              if cutoff is not None else
              'Research prototype. Results are limited to items marked available in a '
              'local catalogue snapshot; availability may have changed. Search results '
              'are visually similar, not verified exact matches.' if products is not None else
              'Research prototype. This search always ranks the closest available images, '
              'even if the catalogue has no suitable match.')
    page = PAGE.replace('__SEARCH_NOTICE__', notice).replace(
        '__FEEDBACK_UI__', FEEDBACK_UI if feedback_log is not None else '').encode()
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
                self.send_bytes(200, page, 'text/html; charset=utf-8')
            elif route == '/categories' and products is not None:
                self.send_json(200, {'categories': categories})
            elif route == '/insights' and feedback_log is not None:
                self.send_bytes(200, INSIGHTS_PAGE.encode(), 'text/html; charset=utf-8')
            elif route == '/insights.json' and feedback_log is not None:
                self.send_json(200, summarize_gaps(feedback_log, active_ids))
            elif route == '/insights.csv' and feedback_log is not None:
                self.send_bytes(200, export_review_csv(summarize_gaps(feedback_log, active_ids)),
                                'text/csv; charset=utf-8')
            elif route.startswith('/image/'):
                ident = unquote(route[len('/image/'):])
                path = images.get(ident) if ID_PATTERN.fullmatch(ident) and ident in active_ids else None
                if path is None:
                    self.send_json(404, {'error': 'Image not found.'})
                else:
                    self.send_bytes(200, path.read_bytes(), IMAGE_TYPES[path.suffix.lower()])
            else:
                self.send_json(404, {'error': 'Page not found.'})

        def do_POST(self):
            url = urlsplit(self.path)
            if url.path == '/feedback' and feedback_log is not None:
                try:
                    origin = self.headers.get('Origin')
                    if origin and origin != f'http://127.0.0.1:{self.server.server_port}':
                        raise ValueError('Feedback must come from this local page.')
                    size = int(self.headers.get('Content-Length', '0'))
                    if not 0 < size <= 2048 or self.headers.get('Content-Type') != 'application/json':
                        raise ValueError('Send a small JSON feedback request.')
                    data = json.loads(self.rfile.read(size))
                    if not isinstance(data, dict) or set(data) != {'category', 'description'}:
                        raise ValueError('Choose a category and describe the missing item.')
                    if (not isinstance(data['category'], str)
                            or data['category'] not in (*categories, 'Other / not carried')):
                        raise ValueError('Choose a feedback category.')
                    if not isinstance(data['description'], str):
                        raise ValueError('Describe the missing item in text.')
                    record_gap(feedback_log, data['category'], data['description'])
                    self.send_json(200, {'recorded': True})
                except (ValueError, OSError, json.JSONDecodeError) as exc:
                    self.send_json(400, {'error': str(exc)})
                return
            if url.path == '/review' and feedback_log is not None:
                try:
                    origin = self.headers.get('Origin')
                    if origin and origin != f'http://127.0.0.1:{self.server.server_port}':
                        raise ValueError('Review must come from this local page.')
                    size = int(self.headers.get('Content-Length', '0'))
                    if not 0 < size <= 2048 or self.headers.get('Content-Type') != 'application/json':
                        raise ValueError('Send a small JSON review request.')
                    data = json.loads(self.rfile.read(size))
                    if not isinstance(data, dict) or set(data) != {'id', 'status', 'article_id'}:
                        raise ValueError('Choose a request and review status.')
                    record_review(feedback_log, data['id'], data['status'], data['article_id'], active_ids)
                    self.send_json(200, {'recorded': True})
                except (ValueError, OSError, json.JSONDecodeError) as exc:
                    self.send_json(400, {'error': str(exc)})
                return
            if url.path != '/search':
                self.send_json(404, {'error': 'Page not found.'}); return
            try:
                chosen = ''
                if url.query:
                    parameters = parse_qs(url.query, keep_blank_values=True)
                    if (products is None or set(parameters) != {'category'}
                            or len(parameters['category']) != 1
                            or parameters['category'][0] not in categories):
                        raise ValueError('Choose an available catalogue category.')
                    chosen = parameters['category'][0]
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= MAX_UPLOAD:
                    raise ValueError('Photo must be under 8 MB.')
                if self.headers.get('Content-Type', '').split(';')[0] not in IMAGE_TYPES.values():
                    raise ValueError('Upload a JPG, PNG or WebP image.')
                image = encoder.open_image(io.BytesIO(self.rfile.read(size)))
                selected = self.headers.get('X-Crop-Box')
                if selected is not None:
                    image = crop_image(image, selected)
                if chosen:
                    filtered = [i for i, ident in enumerate(search_ids)
                                if products[ident]['category'] == chosen]
                    candidate_ids = [search_ids[i] for i in filtered]
                    candidate_vectors = search_vectors[filtered]
                else:
                    candidate_ids, candidate_vectors = search_ids, search_vectors
                matches = rank(candidate_ids, candidate_vectors,
                               encoder.encode([prepare_image(image, preprocess)])[0],
                               limit=12)
                if cutoff is not None and matches[0][1] - matches[1][1] <= cutoff:
                    self.send_json(200, {'mode': 'selected' if selected is not None else 'full',
                                         'decision': 'no_clear_match', 'results': []})
                    return
                self.send_json(200, {'mode': 'selected' if selected is not None else 'full',
                                     'decision': 'ranked',
                                     'results': [products[ident] if products is not None else
                                                 {'id': ident, 'name': names.get(ident) or ident}
                                                 for ident, _ in matches]})
            except (ValueError, OSError) as exc:
                self.send_json(400, {'error': str(exc)})

    return ThreadingHTTPServer(('127.0.0.1', port), Handler)


def serve(images, cache, names, device, port, preprocess='full', policy=None,
          brand_catalogue=None, feedback_log=None):
    server = make_server(images, cache, names, device, port, preprocess=preprocess,
                         policy=policy, brand_catalogue=brand_catalogue,
                         feedback_log=feedback_log)
    print(f'Visual search ({preprocess}): http://127.0.0.1:{server.server_port}/', flush=True)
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
    parser.add_argument('--brand-catalogue', type=Path,
                        help='Optional local product and availability snapshot CSV (serve only)')
    parser.add_argument('--feedback-log', type=Path,
                        help='Optional private JSONL for explicit brand-demo requests (serve only)')
    parser.add_argument('--cache', type=Path, default=Path('reports/visual_search/embeddings.npz'))
    parser.add_argument('--device', choices=('mps', 'cpu'), default='cpu')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--preprocess', choices=('full', 'square-pad'), default='full')
    parser.add_argument('--selective-policy', type=Path,
                        help='Optional private development policy for experimental no-clear-match mode (serve only)')
    args = parser.parse_args()
    if args.batch_size < 1 or not 1 <= args.port <= 65535:
        parser.error('batch-size must be positive and port must be 1–65535')
    if args.step == 'index' and args.selective_policy is not None:
        parser.error('--selective-policy is only available with serve')
    if args.step == 'index' and args.brand_catalogue is not None:
        parser.error('--brand-catalogue is only available with serve')
    if args.step == 'index' and args.feedback_log is not None:
        parser.error('--feedback-log is only available with serve')
    if args.articles and args.brand_catalogue:
        parser.error('Use either --articles or --brand-catalogue, not both')
    try:
        images = catalogue(args.images)
        if args.step == 'index':
            save_index(images, ImageEncoder(args.device), args.cache, args.batch_size, args.preprocess)
            print('Index saved:', args.cache.resolve())
        else:
            serve(images, args.cache, names_from_csv(args.articles), args.device, args.port,
                  args.preprocess, args.selective_policy, args.brand_catalogue, args.feedback_log)
    except (ValueError, OSError, RuntimeError, ImportError, json.JSONDecodeError) as exc:
        parser.exit(2, f'FashionAI visual search: {exc}\n')


if __name__ == '__main__':
    main()
