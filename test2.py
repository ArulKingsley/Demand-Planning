
print('Hello from python!')
import re
html = open('debug_html.html', encoding='utf8').read()
ss = re.findall(r'<select', html)
print('Length of selects:', len(ss))

