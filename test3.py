
print('Testing')
import sys
try:
  import re
  html = open('debug_html.html', encoding='utf8').read()
  print('Read HTML, length:', len(html))
  ss = re.findall(r'<select', html)
  print('Length of selects:', len(ss))
except Exception as e:
  print('Error:', e)
print('Done!')

