import re
content = open('camera.py', 'r', encoding='utf-8').read()
content = re.sub(r'\"\"\"[\s\S]*?\"\"\"', '', content)
open('camera.py', 'w', encoding='utf-8').write(content)
