
import re
html = open('debug_html.html', encoding='utf8').read()
ss = re.findall(r'<select.*?<\/select>', html, re.DOTALL)
print('Length of selects:', len(ss))

