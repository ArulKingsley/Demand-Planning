
from bs4 import BeautifulSoup
with open('debug_html.html', 'r', encoding='utf-8') as f:
    html = f.read()
soup = BeautifulSoup(html, 'html.parser')
for i, s in enumerate(soup.find_all('select')):
    options = [o.text for o in s.find_all('option')]
    print('Select', i, 'has', len(options), 'options')
    if options: print('First option:', options[0])
    print('Parent chain:')
    for p in s.parents:
        if p.name == 'body': break
        print(' ', p.name, p.get('class', []))
    print('-'*40)
