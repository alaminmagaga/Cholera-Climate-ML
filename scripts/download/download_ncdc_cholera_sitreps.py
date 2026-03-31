import requests, re, os

target_dir = r'c:\Users\USER\Cholera Climate ML\data\ncdc\cholera_sitreps'
os.makedirs(target_dir, exist_ok=True)

page_url = 'https://ncdc.gov.ng/diseases/sitreps/?cat=7&name=An+update+of+Cholera+outbreak+in+Nigeria'
base_url = 'https://ncdc.gov.ng'

html = requests.get(page_url, timeout=30).text
pattern = r'<a class=.black-text. href="(/themes/common/files/sitreps/[^"]+\.pdf)" download="([^"]+)"'
matches = re.findall(pattern, html)
seen = set()

for href, name in matches:
    url = base_url + href
    if url in seen:
        continue
    seen.add(url)
    fname = re.sub(r'[\\/:*?<>|]', '_', name)
    fpath = os.path.join(target_dir, fname)
    if os.path.exists(fpath) and os.path.getsize(fpath) > 0:
        print(f'Skipping existing: {fname}')
        continue
    print(f'Downloading: {fname}')
    r = requests.get(url, timeout=60)
    if r.status_code == 200:
        with open(fpath, 'wb') as f:
            f.write(r.content)
        print('  Saved.')
    else:
        print(f'  FAILED (HTTP {r.status_code})')
